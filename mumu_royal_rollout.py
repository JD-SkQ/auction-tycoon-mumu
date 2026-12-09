"""Stage the royal-room policy using its own completed matches and prices."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from mumu_elite_rollout import (TRAINING_INTERVAL, EliteGuide, RealRound, publish_model, read_model_release,
                                final_box_and_rivals, recorded_top_price, reply_delays_for_rounds,
                                suggested_role, verified_room_rounds)
from mumu_live_policy import BargainRoundPolicy, OpeningOnlyPolicy, PREFILL_BID_BUFFER_SECONDS, ProfitRoundPolicy
from mumu_recording_cache import source_stamp


ROYAL_VALIDATION = "富豪场报价与收益同盘验收"
ROYAL_RANK_VALIDATION = "富豪场冲榜候选同盘复核"


def room_prices(rounds: list[RealRound]) -> dict | None:
    terms, entries, recommended, purchase = Counter(), Counter(), Counter(), Counter()
    rush = defaultdict(Counter)
    for row in rounds[:20]:
        summary = row.summary
        lobby = summary.get("lobby_bankroll_start") or {}
        bids = summary.get("final_bid_terms") or {}
        values = tuple(bids.get(key) for key in ("opening", "step", "jump", "attempts"))
        if all(type(value) is int and value > 0 for value in values):
            terms[values] += 1
        if type(entry := lobby.get("shown_entry_fee")) is int and entry > 0:
            entries[entry] += 1
        capital = (lobby.get("rooms") or {}).get("富豪场", {}).get("recommended")
        if type(capital) is int and capital > 0:
            recommended[capital] += 1
        if type(count := summary.get("clue_purchase_capacity")) is int and count > 0:
            purchase[count] += 1
        for turn, fee in summary.get("visible_rush_fees", {}).items():
            rush[turn][fee] += 1
    if not terms or not entries or not recommended:
        return None
    opening, step, jump, attempts = terms.most_common(1)[0][0]
    return {"room":"富豪场", "entry_fee":entries.most_common(1)[0][0],
            "room_recommended_bankroll":recommended.most_common(1)[0][0],
            "final_opening":opening,"bid_step":step,"large_raise":jump,"bid_attempts":attempts,
            "purchase_limit_seen":purchase.most_common(1)[0][0] if purchase else 2,
            "purchase_limit_inferred":not bool(purchase),
            "rush_fees":{turn:fees.most_common(1)[0][0] for turn, fees in rush.items()},
            "simulation_assumptions":{"unsold_penalty":100_000,"loser_rebate_fraction":.25}}


def trained_cap(rounds: list[RealRound], terms: dict) -> int | None:
    if len(rounds) < 20:
        return None
    count = 60 if len(rounds) >= 60 else 20
    prices = [price for row in rounds[:count] if (price := recorded_top_price(
        row.summary, step=terms["bid_step"], opening=terms["final_opening"]))]
    if not prices:
        return None
    return max(prices) if count == 60 else int(median(prices))


def royal_validation(candidate: dict | None, recorded_ids: set[str], *, kind: str = ROYAL_VALIDATION) -> dict | None:
    if candidate is None:
        return None
    evidence = candidate.get("validation") or {}
    if evidence.get("kind") != kind:
        return None
    fitted = set(candidate["completed_real_rounds_at_training"])
    held = set(evidence.get("held_out", ()))
    cohort = set(evidence.get("cohort", ()))
    cap = evidence.get("cap")
    if (type(cap) is not int or cap <= 0 or len(fitted) < TRAINING_INTERVAL or len(held) < 4 or len(cohort) < 20
            or fitted & held or not (fitted | held) <= cohort or not cohort <= recorded_ids):
        return None
    return evidence


def reviewed_royal_performance(review: dict, *, variant: str | None = None) -> tuple[bool, str]:
    from mumu_auction_planner_replay import ROYAL_RECORDED_OPPONENTS, TRAINED

    comparisons = review["配对结果"]
    selected = variant or TRAINED
    observed = comparisons.get(ROYAL_RECORDED_OPPONENTS, {}).get(selected)
    if not observed:
        return False, "缺少按实录对手报价节奏进行的对照"
    if observed["独立盘面"] < 4:
        return False, "可复算的独立验收录像不足四局"
    interval = "按独立盘面重采样95%区间"
    if observed[interval][0] <= 0:
        return False, "使用实录对手节奏时，候选净收益优势仍不确定"
    rows = [variants[selected] for variants in comparisons.values()]
    if any(row[interval][1] < 0 for row in rows):
        return False, "至少一组对手下候选净收益明确退步"
    entry = review["发布验收口径"]["富豪场入场费"]
    if any(row["逐盘最差一成差额95%区间"][1] < -entry for row in rows):
        return False, "至少一组对手下尾部净收益明确多亏超过一份入场费"
    return True, "录像节奏组净收益明确改善，各组未见明显收益或大亏退步"


def publish_reviewed_royal(release: Path, model: Path, training: dict, report: Path, cohort: set[str],
                           *, restrict_final_bid: bool = True) -> None:
    raw = report.read_bytes()
    review = json.loads(raw)
    fitted = set(training.get("训练时已核实的富豪场真机局", ()))
    rules = review.get("发布验收口径") or {}
    evidence = {"kind": ROYAL_VALIDATION, "cohort": sorted(cohort), "held_out": review["留出录像"],
                "cap": rules.get("富豪场报价上限"), "report": str(report.resolve()),
                "report_sha256": sha256(raw).hexdigest()}
    acceptable, explanation = reviewed_royal_performance(review)
    if (review["场次"] != "富豪场" or rules.get("首笔风险保护") is not restrict_final_bid or not acceptable
            or review.get("候选模型SHA256") != sha256(model.read_bytes()).hexdigest()
            or training.get("续训起点", {}).get("来源场次") not in ("新贵场", "富豪场")
            or not set(review["训练录像"]) <= fitted
            or not royal_validation({"completed_real_rounds_at_training": fitted, "validation": evidence}, cohort)):
        raise ValueError(f"富豪场报价验收证据不足：{explanation}")
    publish_model(release, model, fitted, review["角色"], validation=evidence)


def publish_low_wallet_clue_review(path: Path, report: Path, release: dict, rounds: list[RealRound]) -> dict:
    from mumu_auction_planner_replay import FREE_ONLY, ROYAL_RECORDED_OPPONENTS

    raw = report.read_bytes()
    result = json.loads(raw)
    method = result["线索投入复核口径"]
    scope = release.get("validation") or {}
    ids = set(result["留出录像"])
    recorded = {row.key: row for row in rounds}
    if (result["场次"] != "富豪场" or result["角色"] != release.get("suggested_role")
            or method.get("现用模型SHA256") != release["model_sha256"]
            or method.get("我方开局余额") != "逐局录像余额" or method.get("首笔风险保护") is not True
            or method.get("富豪场报价上限") != scope.get("cap")
            or ids & set(release["completed_real_rounds_at_training"])
            or len(ids) < 4 or not ids <= recorded.keys()):
        raise ValueError("免费线索复核须绑定本场、现用模型、实际录得的余额和独立盘面")
    played = ids - set(scope["cohort"])
    all_groups = {name: group[FREE_ONLY] for name, group in result["配对结果"].items()}
    primary = all_groups[ROYAL_RECORDED_OPPONENTS]
    interval = "按独立盘面重采样95%区间"
    prospective = [row for row in primary["逐盘净收益"] if row["盘面"] in played]
    if (primary[interval][0] <= 0 or len(prospective) < 2
            or any(row["相对现用每局净增量"] <= 0 for row in prospective)
            or any(row[interval][1] < 0 or row["相对现用逐盘最差一成差额"] < 0 for row in all_groups.values())):
        raise ValueError("免费线索的净收益优势或尾部表现尚未得到足够的同盘验证")
    wallets = [recorded[key].summary["lobby_bankroll_start"]["wallet"] for key in ids]
    evidence = {"model_sha256": release["model_sha256"], "role": result["角色"], "cap": scope["cap"],
                "wallet_range": [min(wallets), max(wallets)], "held_out": sorted(ids),
                "prospective": sorted(played), "mean_delta": primary["相对现用每局净增量"],
                "interval": primary[interval], "report": str(report.resolve()), "report_sha256": sha256(raw).hexdigest()}
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(evidence, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    pending.replace(path)
    return evidence


class RoyalRollout:
    def __init__(self, config: Path, active: Path):
        self.data = json.loads(config.read_text(encoding="utf-8"))
        self.folders = (active.resolve(),)
        self.digest = None
        self.parts = None
        self.clue_auctions_trained = False
        self.heterogeneous_aggression = False
        self.clue_weights = None
        self.maximize_profit = self.data.get("maximize_profit", False)
        self.restrict_final_bid = self.data.get("restrict_final_bid", True)
        self.max_final_bid = self.data.get("max_final_bid")
        if self.max_final_bid is not None and (type(self.max_final_bid) is not int or self.max_final_bid <= 0):
            raise ValueError("富豪场最高报价须为正整数")
        self.single_game_rank = self.data.get("single_game_rank_candidate") is True
        self.forecast_width = self.data.get("forecast_width", 1.)
        self.contested_clue_margin = self.data.get("contested_clue_margin", 0.)
        if not 0. <= self.contested_clue_margin < float("inf"):
            raise ValueError("争价线索的额外收益门槛须为非负有限数")
        self.tail_guard = None
        if guard := self.data.get("terminal_tail_guard"):
            width, steps = guard["width"], guard["tail_steps"]
            if not 1. <= width < float("inf") or not 0. <= steps < float("inf"):
                raise ValueError("富豪场尾损保护的区间倍率或亏损上限无效")
            self.tail_guard = width, steps
        if self.single_game_rank and (not self.maximize_profit or self.tail_guard is not None):
            raise ValueError("富豪场冲榜配置须启用收益决策并关闭额外尾损保护")
        self.clue_budget_review = Path(self.data["release"]).with_name("富豪场免费线索策略验收.json")
        self.withdrawal_review_path = Path(path) if (path := self.data.get("clue_withdrawal_review")) else None
        self.withdrawal_review_key = None
        self.withdrawal_review = None

    def rounds(self) -> list[RealRound]:
        return verified_room_rounds(self.folders, "富豪场")

    def policy(self, *, role: str = "通用角色", wallet: int | None = None):
        rounds = self.rounds()
        release = Path(self.data["release"])
        status = {"verified_royal_completed":len(rounds), "next_royal_round":len(rounds)+1, "stage":"记录开场价"}
        if len(rounds) >= 20:
            observed = room_prices(rounds)
            ready = observed is not None and trained_cap(rounds, observed) is not None
            if self.maximize_profit:
                # Continue opening-price collection while the new model fits or awaits validation.
                status["training_pending"] = ready
            else:
                status["awaiting_training"] = ready
        if len(rounds) < 20 or not release.is_file():
            return OpeningOnlyPolicy(), status
        candidate = read_model_release(release)
        if candidate is None:
            return OpeningOnlyPolicy(), status
        recorded_ids = {row.key for row in rounds}
        verified_training = len(set(candidate["completed_real_rounds_at_training"]) & recorded_ids)
        approval_kind = ROYAL_RANK_VALIDATION if self.single_game_rank else ROYAL_VALIDATION
        approval = royal_validation(candidate, recorded_ids, kind=approval_kind) if self.maximize_profit else None
        if (self.maximize_profit and approval is None) or (not self.maximize_profit and verified_training < 20):
            return OpeningOnlyPolicy(), status
        model, digest = Path(candidate["model"]), candidate["model_sha256"]
        terms = json.loads(Path(self.data["room_prices"]).read_text(encoding="utf-8"))
        cap = trained_cap(rounds, terms)
        if cap is None:
            return OpeningOnlyPolicy(), status
        if approval:
            cap = min(cap, approval["cap"])
        if self.max_final_bid is not None:
            cap = min(cap, self.max_final_bid)
        if self.digest != digest:
            import torch

            from mumu_box_value import CATALOG_PATH, read_catalog
            from mumu_generic_selfplay import (SINGLE_GAME_BONUS_FLOOR, checkpoint_clue_model, load_weights,
                                               recorded_room_context, weight_arrays)
            from mumu_role_learning import RoleEncoder

            saved = torch.load(model, map_location="cpu", weights_only=True)
            if self.single_game_rank and saved.get("single_game_rank_bonus") != {"floor": SINGLE_GAME_BONUS_FLOOR, "multiplier": 2}:
                raise ValueError("富豪场冲榜配置须加载单局得分翻倍训练的权重")
            self.clue_auctions_trained = bool(saved.get("clue_auctions_trained"))
            self.heterogeneous_aggression = bool(saved.get("heterogeneous_aggression"))
            self.clue_weights = weight_arrays(extra) if (extra := checkpoint_clue_model(saved)) is not None else None
            review_deal = {"training_ids": set(candidate["completed_real_rounds_at_training"]),
                           "validation_ids": set(approval["held_out"]),
                           "empirical_mean": True, "read_card_stars": True} if approval else {}
            make, training, _, encoder, info = recorded_room_context(
                list(self.folders), Path(self.data["room_prices"]), Path(self.data["layout_audit"]),
                coin_scale=saved["coin_scale"], **review_deal)
            first = make(training[0], 0, recorded=True)
            if saved["schema"] == 2:
                encoder = RoleEncoder(encoder.categories, coin_scale=encoder.coin_scale)
            self.parts = (encoder, weight_arrays(load_weights(model, encoder, "富豪场")), first.prior,
                          read_catalog(CATALOG_PATH), info["盲盒估值先验"])
            self.digest = digest
        totals, rivals = final_box_and_rivals(row.summary for row in rounds) if self.maximize_profit else ((), ())
        delays = reply_delays_for_rounds(self.folders, rounds, terms["final_opening"], terms["bid_step"]) if approval else ()
        if approval and self.withdrawal_review_path:
            key = digest, role, cap, source_stamp((self.withdrawal_review_path,))
            if self.withdrawal_review_key != key:
                from mumu_clue_withdrawal import load_withdrawal_review

                self.withdrawal_review_key = key
                try:
                    self.withdrawal_review = load_withdrawal_review(self.withdrawal_review_path, digest, role,
                                                                   room="富豪场", cap=cap)
                except (OSError, ValueError, KeyError, TypeError, EOFError, RuntimeError):
                    self.withdrawal_review = None
        review = self.withdrawal_review if approval else None
        if review is not None:
            status["clue_withdrawal_review_model"] = review[0]
        guide = EliteGuide(*self.parts, cap or 0, role=role, opening=terms["final_opening"],
                           step=terms["bid_step"], jump=terms["large_raise"],
                           clue_auctions_trained=self.clue_auctions_trained, clue_weights=self.clue_weights,
                           totals=totals, rival_prices=rivals, reply_delays=delays, forecast_width=self.forecast_width,
                           heterogeneous_aggression=self.heterogeneous_aggression,
                           contested_clue_margin=self.contested_clue_margin if approval else 0.,
                           withdrawal_review=review)
        status.update(trained_model=digest, verified_rounds_in_model=verified_training, cap=cap,
                      suggested_role=candidate.get("suggested_role"), awaiting_training=False,
                      stage="前60局最高成交价" if len(rounds) >= 60 else "前20局成交价中位数")
        if approval:
            status.update(stage="平均净收益，按已验收的阶段上限报价", training_pending=False,
                          verified_rounds_at_review=len(approval["cohort"]),
                          lowest_bid_shortcut=False, bid_prefill_extra_seconds=PREFILL_BID_BUFFER_SECONDS,
                          bid_verified_rank_frames=2,
                          lead_prefill_enabled=self.data.get("prepare_while_leading", False) is True,
                          lead_prefill_requires_rival=True)
            if self.single_game_rank:
                status.update(stage="单局收益冲榜候选", single_game_rank_candidate=True, 终拍尾损保护=None)
            if self.tail_guard is not None:
                status["终拍尾损保护"] = self.data["terminal_tail_guard"]
                status["参考估值压平对照"] = "随终拍决策记录候选结果"
            if self.contested_clue_margin:
                status["争价线索额外收益门槛"] = self.contested_clue_margin
            if type(wallet) is int and self.clue_budget_review.is_file():
                try:
                    review = json.loads(self.clue_budget_review.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    review = None
                if isinstance(review, dict) and (review.get("model_sha256"), review.get("role"), review.get("cap")) == (digest, role, cap):
                    limits = review.get("wallet_range")
                    if (isinstance(limits, list) and len(limits) == 2 and all(type(value) is int for value in limits)
                            and limits[0] <= wallet <= limits[1]):
                        guide.agent.allow_paid_clues = False
                        guide.agent.allow_clue_auction = False
                        status["线索策略"] = {"模式": "只用免费线索", "验收余额范围": limits}
            return ProfitRoundPolicy(guide, opening=terms["final_opening"], step=terms["bid_step"],
                                     jump=terms["large_raise"], attempts=terms["bid_attempts"],
                                     dynamic_controls=True, entry_fee=terms["entry_fee"],
                                     guard_first_bid=True, max_price=cap, tail_guard=self.tail_guard,
                                     prepare_while_leading=status["lead_prefill_enabled"],
                                     restrict_final_bid=self.restrict_final_bid), status
        return BargainRoundPolicy(cap, guide=guide, opening=terms["final_opening"], step=terms["bid_step"],
                                  jump=terms["large_raise"], attempts=terms["bid_attempts"], dynamic_controls=True), status


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--active", type=Path, required=True)
    parser.add_argument("--publish-model", type=Path)
    parser.add_argument("--training-report", type=Path)
    parser.add_argument("--spending-report", type=Path, help="发布本模型在实录余额区间内的免费线索决策")
    args = parser.parse_args()
    rollout = RoyalRollout(args.config, args.active)
    rounds = rollout.rounds()
    if bool(args.publish_model) != bool(args.training_report):
        parser.error("发布须同时指定续训模型和训练报告")
    if args.spending_report:
        if args.publish_model:
            parser.error("线索投入复核应当与模型发布分开运行")
        release = read_model_release(Path(rollout.data["release"]))
        if royal_validation(release, {row.key for row in rounds}) is None:
            parser.error("此场次没有已经验收的实盘模型")
        review = publish_low_wallet_clue_review(rollout.clue_budget_review, args.spending_report, release, rounds)
        print(json.dumps(review, ensure_ascii=False, indent=2))
        return
    if args.publish_model:
        training = json.loads(args.training_report.read_text(encoding="utf-8"))
        trained_rounds = set(training.get("训练时已核实的富豪场真机局", ()))
        verified = len(trained_rounds & {row.key for row in rounds})
        source_room = training.get("续训起点", {}).get("来源场次")
        if verified < TRAINING_INTERVAL or source_room not in ("新贵场", "富豪场"):
            parser.error("富豪场须有至少10局真机记录并从已有模型续训")
        release = Path(rollout.data["release"])
        publish_model(release, args.publish_model.resolve(), trained_rounds, suggested_role(training))
    _, status = rollout.policy()
    print(json.dumps(status,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
