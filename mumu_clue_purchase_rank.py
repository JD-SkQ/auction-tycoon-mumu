"""Shared card scores fitted to paired same-price purchases."""

from __future__ import annotations

from collections import Counter
from math import isfinite
from statistics import fmean

import numpy as np

from mumu_box_value import GRADES
from mumu_clue_sim import CATEGORIES, METRICS, REVEALS, SELECTORS


METRIC_TYPES = tuple(dict.fromkeys(METRICS.values()))


def purchase_features(view, action: int, step: int, *, version: int = 1) -> np.ndarray:
    """Build the same features for a card in any slot. Read only visible information."""
    rule = view.cards[action-1].rule
    observed = (*view.private_clues, *view.public_clues)
    visible = len(view.board)
    shapes = sum(item.shape is not None for item in view.board)
    grades = Counter(item.rarity for item in view.board if item.rarity)
    categories = Counter(item.category for item in view.board if item.category)
    group_keys = tuple(key for key in (rule.grade, *rule.categories) if key)
    same_number = any(clue.scope == rule.scope and clue.metric == rule.metric and clue.number is not None
                      for clue in observed) if rule.metric else False
    revealed = tuple(field in rule.reveals for field in REVEALS)
    count = rule.count or 0
    overview = (min(2., view.evidence/4), view.estimate/(10*step), view.spent/step, view.cash/(20*step),
                visible/24, shapes/24, sum(grades.values())/24, sum(categories.values())/24)
    scope = (rule.scope or (None,))[0]
    semantic_interactions = (tuple(rule.selector == name and flag for name in SELECTORS for flag in revealed)
                             if version >= 2 else ())
    return np.array((
        *revealed, rule.full_artwork, count/8, (rule.random_categories or 0)/6, (rule.cells or 0)/12,
        *(rule.metric == metric for metric in METRIC_TYPES), *(rule.selector == name for name in SELECTORS),
        *(rule.grade == rarity for rarity in GRADES), *(name in rule.categories for name in CATEGORIES),
        *(scope == name for name in ("全箱", "品质", "品类", "占格数", "组合")),
        same_number, sum(grades.get(k, 0)+categories.get(k, 0) for k in group_keys)/12,
        view.legal_prices[action]/step, *(view.round == turn for turn in (1, 2, 3, 4)), *overview,
        *(flag*count/8 for flag in revealed),
        *(flag*value for flag in revealed for value in overview[:2]+overview[4:]),
        *semantic_interactions,
    ), dtype=np.float64)


def fit_purchase_rankers(pairs, *, step: int, seed: int, against_wait: bool = False,
                         quote_tail_weight: float = 0.) -> tuple[dict, dict]:
    import torch
    from torch import nn
    from torch.nn import functional as F

    if not pairs:
        raise ValueError("缺少可比较的同价选购配对")
    left = np.stack([purchase_features(pair.view, pair.offer, step, version=2) for pair in pairs])
    def excess_loss(net):
        return max(0, -net-step) if net is not None else 0

    target = np.array([(pair.gain - quote_tail_weight * (excess_loss(pair.bid_quote_margin)
                       - excess_loss(pair.wait_quote_margin))) / step for pair in pairs], dtype=np.float64)
    right = (np.zeros_like(left) if against_wait else
             np.stack([purchase_features(pair.view, pair.reference_action, step, version=2) for pair in pairs]))
    delta = left-right
    # Fit the difference of two scores. Constant state and price terms cancel.
    ridge = np.linalg.solve(delta.T @ delta + 8*np.eye(delta.shape[1]), delta.T @ target)
    torch.manual_seed(seed)
    network = nn.Sequential(nn.Linear(left.shape[1], 24), nn.ReLU(), nn.Linear(24, 1, bias=False))
    optimizer = torch.optim.AdamW(network.parameters(), lr=.001, weight_decay=.02)
    l, r, y = (torch.as_tensor(values, dtype=torch.float32) for values in (left, right, target[:, None]))
    for _ in range(16):
        for batch in torch.randperm(len(target)).split(128):
            predicted = network(l[batch])
            if not against_wait:
                predicted = predicted - network(r[batch])
            loss = F.mse_loss(predicted, y[batch])
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(network.parameters(), 2.)
            optimizer.step()
    models = {
        "共享线性评分": {"kind":"ridge", "feature_version":2, "weights":ridge.tolist()},
        "共享神经网络评分": {"kind":"relu", "feature_version":2, "incoming":network[0].weight.detach().numpy().tolist(),
                       "bias":network[0].bias.detach().numpy().tolist(),
                       "outgoing":network[2].weight.detach().numpy()[0].tolist()},
    }
    if against_wait:
        for model in models.values():
            model["against_wait"] = True
            model["quote_tail_weight"] = quote_tail_weight
    stats = {"对比数":len(pairs), "录像数":len({pair.recording for pair in pairs}),
             "两张收益不同":int(np.count_nonzero(target)),
             "与旧模型原选卡比较":sum(pair.chosen_in_baseline or pair.reference_chosen_in_baseline for pair in pairs),
             "两张收益差绝对值均值":round(fmean(abs(pair.gain) for pair in pairs)), "特征数":left.shape[1]}
    return models, stats


class PurchaseRanker:
    def __init__(self, model: dict, step: int, *, matching_draws_only: bool = False):
        self.step = step
        self.feature_version = model.get("feature_version", 1)
        self.against_wait = model.get("against_wait", False)
        self.minimum_gain = model.get("minimum_gain", 0.)
        self.matching_draws_only = matching_draws_only
        self.weights = np.array(model["weights"] if model["kind"] == "ridge" else model["outgoing"])
        self.incoming = np.array(model["incoming"]) if model["kind"] == "relu" else None
        self.bias = np.array(model["bias"]) if model["kind"] == "relu" else None

    def score(self, view, action: int) -> float:
        if action == 0:
            return 0.
        values = purchase_features(view, action, self.step, version=self.feature_version)
        if self.incoming is not None:
            values = np.maximum(self.incoming @ values + self.bias, 0.)
        return float(self.weights @ values)

    def choose(self, view, original: int, *, scores_out: dict | None = None) -> int:
        if self.against_wait and view.phase == 0:
            from mumu_generic_selfplay import purchase_card_identity

            if original and view.legal_prices.get(original) == 0:
                return original
            options = [slot for slot, price in view.legal_prices.items() if 1 <= slot <= 3 and price > 0]
            options.sort(key=lambda slot: purchase_card_identity(view, slot))
            scores = {slot: self.score(view, slot) for slot in options}
            if scores_out is not None:
                scores_out.update(scores)
            return max((slot for slot in options if scores[slot] > self.minimum_gain), key=scores.__getitem__, default=0)
        if view.phase != 0 or not 1 <= original <= 3 or not (cost := view.legal_prices.get(original)):
            return original
        reference = view.cards[original-1].rule
        peers = [action for action, price in view.legal_prices.items() if 1 <= action <= len(view.cards)
                 and price == cost and (action == original or not self.matching_draws_only
                                        or reference.shares_random_draw(view.cards[action-1].rule))]
        if len(peers) < 2:
            return original
        from mumu_generic_selfplay import purchase_card_identity

        peers.sort(key=lambda action: purchase_card_identity(view, action))
        scores = {action: self.score(view, action) for action in peers}
        if scores_out is not None:
            scores_out.update(scores)
        return max(peers, key=lambda action: (scores[action], action == original))


def replay_purchase_ranking(pairs, models: dict, *, step: int) -> dict:
    """Report held-out comparisons, including decisions where the old policy did buy."""
    result = {}
    for name, model in models.items():
        ranker = PurchaseRanker(model, step)
        gains, old_purchased = [], []
        predictions, differences = [], []
        for pair in pairs:
            prediction = ranker.score(pair.view, pair.offer)-ranker.score(pair.view, pair.reference_action)
            if not isfinite(prediction):
                raise ValueError("选购收益预测不是有限数")
            predictions.append(prediction)
            differences.append(pair.gain)
            gains.append(pair.gain if prediction > 0 else 0)
            if pair.chosen_in_baseline:
                old_purchased.append(-pair.gain if prediction < 0 else 0)
            elif pair.reference_chosen_in_baseline:
                old_purchased.append(gains[-1])
        non_ties = [(p, d) for p, d in zip(predictions, differences, strict=True) if d]
        result[name] = {"配对数":len(gains), "逐对改变参考动作的平均净差":round(fmean(gains)) if gains else None,
                        "收益不同的配对":len(non_ties), "收益方向正确":sum(p*d > 0 for p,d in non_ties),
                        "旧模型已买的配对":len(old_purchased),
                        "旧模型已买时改选平均净差":round(fmean(old_purchased)) if old_purchased else None}
    return result
