"""Learn when another bid on a previously contested clue is worth making."""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from hashlib import sha256
import json
from math import log1p
from pathlib import Path

from mumu_clue_sim import ALL
from mumu_generic_selfplay import RUSH


def withdrawal_features(view, action):
    if view.phase != 2 or not 4 <= action < RUSH:
        return None
    position = view.round, 2, action
    own = sum((event.round, event.phase, event.action) == position for event in view.own_actions)
    if not own:
        return None
    other = [event for event in view.public_actions if event.seat != view.seat
             and (event.round, event.phase, event.action) == position]
    card = view.cards[action-4]
    rule = card.rule
    opening = view.opening_price
    price = view.legal_prices[action]
    learns_known_number = bool(rule.metric and rule.scope and any(
        clue.metric == rule.metric and clue.scope == rule.scope and clue.number is not None
        for clue in (*view.private_clues, *view.public_clues)))
    return (view.round/4, price/opening, log1p(price/card.price), log1p(own), log1p(len(other)),
            len({event.seat for event in other})/3, view.spent/opening, view.estimate/opening,
            log1p(view.evidence), len(rule.reveals)/3,
            rule.full_artwork, "轮廓" in rule.reveals, "品质" in rule.reveals, "品类" in rule.reveals,
            rule.metric == "总价值", bool(rule.metric and "价值" in rule.metric), bool(rule.metric),
            rule.scope == ALL, bool(rule.grade), bool(rule.categories), learns_known_number)


def choose_withdrawal_bid(view, policy, model, withdrawn, counts):
    legal = {action:price for action,price in view.legal_prices.items() if (view.round, action) not in withdrawn}
    while True:
        offered = replace(view, legal_prices=legal)
        action = policy(offered)
        features = withdrawal_features(offered, action)
        if features is None or model.predict([features])[0] > 0.:
            return action
        withdrawn.add((view.round, action))
        counts["模型退出本轮该线索竞价"] += 1
        del legal[action]


def fit_withdrawal_models(pairs, *, seed, typical_step):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge

    records = [(values, pair.bid_net-pair.withdrawal.net, pair.recording)
               for pair in pairs if (values := withdrawal_features(pair.view, pair.offer)) is not None]
    if not records:
        raise ValueError("没有可训练的再次竞价与退出配对")
    features, gains, identities = zip(*records, strict=True)
    counts = Counter(identities)
    weights = [len(identities)/(len(counts)*counts[identity]) for identity in identities]
    labels = [gain/typical_step for gain in gains]
    bounded = [max(-2., min(2., gain)) for gain in labels]
    models = {"退出判定·岭回归": Ridge(alpha=12.).fit(features, bounded, sample_weight=weights),
              "退出判定·浅层提升树": HistGradientBoostingRegressor(
                  max_iter=80, learning_rate=.07, max_leaf_nodes=7, min_samples_leaf=24,
                  l2_regularization=1., random_state=seed).fit(features, bounded, sample_weight=weights)}
    return models, {"独立录像数":len(counts), "实际训练配对数":len(features),
                    "净增量训练截尾档数":2, "超过训练截尾的配对数":sum(raw!=clipped for raw,clipped in zip(labels,bounded))}


@dataclass(frozen=True)
class WithdrawalRidge:
    coefficients: tuple[float, ...]
    intercept: float

    def predict(self, features):
        return [self.intercept + sum(coefficient*value for coefficient,value in zip(self.coefficients,row,strict=True))
                for row in features]


@dataclass(frozen=True)
class WithdrawalTrees:
    trees: tuple
    baseline: float

    @staticmethod
    def leaf_value(nodes, row):
        index = 0
        while True:
            leaf, value, feature, threshold, left, right, missing_left = nodes[index]
            if leaf:
                return value
            observed = row[feature]
            goes_left = missing_left if observed != observed else observed <= threshold
            index = left if goes_left else right

    def predict(self, features):
        return [self.baseline + sum(self.leaf_value(nodes,row) for nodes in self.trees) for row in features]


def portable_withdrawal_artifact(artifact):
    """Export inference-only parameters without serializing the fitting libraries."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge

    portable = {}
    for name, model in artifact["models"].items():
        if isinstance(model,Ridge):
            portable[name] = {"kind":"ridge", "coefficients":model.coef_.tolist(), "intercept":float(model.intercept_)}
            continue
        if not isinstance(model,HistGradientBoostingRegressor) or model.n_trees_per_iteration_ != 1:
            raise ValueError("不支持导出此停追模型")
        trees = []
        for (tree,) in model._predictors:
            nodes = tree.nodes
            if nodes["is_categorical"].any():
                raise ValueError("线索停追的树模型只接受数值特征")
            trees.append([[bool(node["is_leaf"]),float(node["value"]),int(node["feature_idx"]),float(node["num_threshold"]),
                           int(node["left"]),int(node["right"]),bool(node["missing_go_to_left"])] for node in nodes])
        portable[name] = {"kind":"trees", "trees":trees, "baseline":float(model._baseline_prediction.item())}
    return {**artifact, "models":portable}


def load_withdrawal_artifact(path: Path):
    if path.suffix.lower() != ".json":
        import joblib

        return joblib.load(path)
    artifact = json.loads(path.read_text(encoding="utf-8"))
    loaded = {}
    for label,model in artifact["models"].items():
        if model["kind"] == "ridge":
            loaded[label] = WithdrawalRidge(tuple(model["coefficients"]),model["intercept"])
        elif model["kind"] == "trees":
            loaded[label] = WithdrawalTrees(tuple(model["trees"]),model["baseline"])
        else:
            raise ValueError("线索停追文件包含未知模型类型")
    return {**artifact, "models":loaded}


def load_withdrawal_review(manifest, base_digest, role, *, room="新贵场", cap=None):
    release = json.loads(manifest.read_text(encoding="utf-8"))
    if release["role"] != role or release["base_sha256"] != base_digest:
        return None
    if cap is not None and release.get("cap") != cap:
        return None
    model = Path(release["model"])
    digest = sha256(model.read_bytes()).hexdigest()
    if digest != release["sha256"]:
        raise ValueError("退出线索竞价的旁路模型校验值变化")
    artifact = load_withdrawal_artifact(model)
    if artifact["schema"] != 1 or artifact["room"] != room or artifact["base_sha256"] != base_digest:
        raise ValueError("退出线索竞价的旁路模型与本场现用模型不匹配")
    return digest, artifact["models"][release["candidate"]]


def audit_withdrawal_costs(recommendations, orders):
    """Match shadow recommendations to verified auction receipts without assigning counterfactual profit."""
    attempted = set()
    accepted = set()
    paid = defaultdict(set)
    for order in orders:
        if order.get("label") != "竞价" or type(price := order.get("price")) is not int or price <= 0:
            continue
        key = order.get("turn"), order.get("slot"), price
        status = order.get("status")
        if status == "已提交线索竞价":
            attempted.add(key)
        elif status == "线索竞价回执已核实":
            accepted.add(key)
        elif status == "线索竞价成交已核实":
            accepted.add(key)
            paid[key[:2]].add(price)

    decisions = {}
    stop_at = {}
    for row in recommendations:
        key = row["round"], row["slot"], row["price"]
        if key in decisions:
            continue
        slot = key[:2]
        awards = paid.get(slot, ())
        confirmed_price = next(iter(awards)) if len(awards) == 1 else None
        submitted = key in attempted or key in accepted
        decisions[key] = {**row, "实际提交":submitted, "有精确回执":key in accepted,
                          "当轮同槽已核实成交价":confirmed_price}
        if submitted and row["candidate_would_withdraw"]:
            stop_at[slot] = min(stop_at.get(slot, key[2]), key[2])

    costs = []
    for (turn, slot), cutoff in sorted(stop_at.items()):
        awards = paid.get((turn, slot), ())
        if len(awards) == 1 and (price := next(iter(awards))) >= cutoff:
            costs.append({"轮次":turn, "槽位":slot, "候选建议停止时的最低价":cutoff, "实盘成交支出":price})
    return {"已评分的继续报价":len(decisions),
            "建议停止但实盘已提交":sum(d["candidate_would_withdraw"] and d["实际提交"] for d in decisions.values()),
            "建议停止后实际支出":sum(row["实盘成交支出"] for row in costs),
            "对应成交":costs, "逐笔":list(decisions.values())}
