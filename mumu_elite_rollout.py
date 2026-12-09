"""Stage the new elite-room model by completed real matches and verified receipts."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from functools import lru_cache
from hashlib import sha256
import json
from math import ceil, isfinite
from pathlib import Path
from random import Random
from time import monotonic
from statistics import fmean

from mumu_auction_sim import DEFAULT_OPENING
from mumu_box_value import complete_settlement, match_order
from mumu_clue_receipts import with_recovered_auction_receipts
from mumu_elite_grade_prior import EliteGradePrior, blend_grade_price
from mumu_live_policy import (BargainRoundPolicy, LIVE_PROFIT_AGGRESSION, PREFILL_BID_BUFFER_SECONDS,
                              ProfitRoundPolicy, rescale_forecast)

TRAINING_INTERVAL = 10


def reference_cap_collapsed(row: dict, values: tuple[float, ...]) -> bool:
    interval = row.get("estimate")
    return bool(interval and len(values) > 1 and min(values) == max(values) == interval[1])


def retain_reference_samples(wider: tuple[float, ...], capped: tuple[float, ...]) -> tuple[float, ...]:
    # Keep about one tenth of the probability at the original reference cap.
    return wider + capped[:(len(wider)+8)//9]

try:
    from ujson import loads as _fast_event_loads
except (ImportError, OSError):
    _fast_event_loads = json.loads


def _event_rows(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            try:
                yield _fast_event_loads(line)
            except ValueError:
                # Keep the standard decoder's syntax and error reporting for legacy rows.
                yield json.loads(line)


def read_model_release(path: Path) -> dict | None:
    if not path.is_file():
        return None
    candidate = json.loads(path.read_text(encoding="utf-8"))
    model = Path(candidate["model"])
    if model.is_file() and sha256(model.read_bytes()).hexdigest() == candidate["model_sha256"]:
        return candidate
    return None


def public_initial_model(config: dict) -> Path:
    path = config.get("initial_model") or config.get("remote_training", {}).get("initial_model")
    if not path:
        raise ValueError("大众场未配置基础模型")
    return Path(path)


def load_clue_review(path: Path, encoder, room: str):
    from mumu_generic_selfplay import checkpoint_clue_model, load_weights, weight_arrays
    import torch

    if review := read_model_release(path):
        model = Path(review["model"])
        checkpoint = torch.load(model, map_location="cpu", weights_only=True)
        network = load_weights(model, encoder, room)
        extra = checkpoint_clue_model(checkpoint)
        return (review["model_sha256"], weight_arrays(network), weight_arrays(extra) if extra is not None else None,
                bool(checkpoint.get("clue_auctions_trained")), bool(checkpoint.get("heterogeneous_aggression")))
    return None


def publish_model(path: Path, model: Path, rounds: set[str], role: str | None, *, validation: dict | None = None) -> None:
    previous = read_model_release(path)
    if previous and len(previous["completed_real_rounds_at_training"]) >= len(rounds):
        return
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"model":str(model), "model_sha256":sha256(model.read_bytes()).hexdigest(),
                                     "completed_real_rounds_at_training":sorted(rounds), "suggested_role":role,
                                     **({"validation":validation} if validation else {})},
                                    ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    temporary.replace(path)


@dataclass(frozen=True)
class RealRound:
    key: str
    summary: dict


def verified_recoveries(folder: Path) -> dict[str, dict]:
    if not (folder/"batch.jsonl").is_file():
        return {}
    from mumu_live_batch import read_journal

    return {row["folder"]:row for row in read_journal(folder/"batch.jsonl")
            if row.get("event") == "完成一局" and row.get("recovery_folder")}


def recorded_rounds(folder: Path, *, match_names: set[str] | None = None):
    """Read one summary per match, including verified continuation receipts."""
    recoveries = verified_recoveries(folder)
    resume_names = {row["recovery_folder"] for row in recoveries.values()}
    for path in sorted(folder.glob("*/summary.json"), key=lambda file: match_order(file.parent.name)):
        name = path.parent.name
        if name in resume_names or (match_names is not None and name not in match_names):
            continue
        try:
            summary = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        continuation = None
        if completed := recoveries.get(name):
            continuation = folder/completed["recovery_folder"]
            try:
                resumed = json.loads((continuation/"summary.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            result = completed.get("settlement") or {}
            picture = completed.get("settlement_screenshot")
            before = (summary.get("lobby_bankroll_start") or {}).get("wallet")
            after = (completed.get("lobby_bankroll") or {}).get("wallet")
            if (not all(record.get("recording_verification", {}).get("readable") for record in (summary, resumed))
                    or not complete_settlement(result) or not picture or not all(type(v) is int for v in (before, after))
                    or after-before != result.get("my_delta") or summary.get("room") != resumed.get("room")):
                continue
            frame = (path.parent/picture).resolve()
            if frame.parent not in (path.parent.resolve(), continuation.resolve()) or not frame.is_file():
                continue
            outcome = resumed if frame.parent == continuation.resolve() else summary
            summary = {**summary, "settlement":result, "settlement_frame":picture,
                       "settlement_layout":outcome.get("settlement_layout"),
                       "lobby_bankroll_return":completed["lobby_bankroll"],
                       "last_visible_final_ranking":resumed.get("last_visible_final_ranking") or
                                                     summary.get("last_visible_final_ranking", []),
                       "recording_continuation":continuation.name}
            for field in ("clues", "clue_trials", "visible_clue_bids", "rushes"):
                summary[field] = [*summary.get(field, ()), *resumed.get(field, ())]
        yield path, summary, continuation


def recorded_events(path: Path, continuation: Path | None = None, *, recover_auction_receipts: bool = True) -> list[dict]:
    events = list(_event_rows(path.with_name("events.jsonl")))
    if continuation is not None:
        offset = events[-1]["seconds"]+.1 if events else 0
        for index, row in enumerate(_event_rows(continuation/"events.jsonl")):
            row["seconds"] = round(row["seconds"]+offset, 2)
            if index == 0:
                row["recording_break"] = True
            if image := row.get("image"):
                row["image"] = (Path("..")/continuation.name/image).as_posix()
            events.append(row)
    return list(with_recovered_auction_receipts(events)) if recover_auction_receipts else events


def verified_room_rounds(folders: tuple[Path, ...], room: str) -> list[RealRound]:
    recordings = {}
    for folder in folders:
        for path, summary, continuation in recorded_rounds(folder):
            if not (path.parent.name.startswith("第") and "局-第" in path.parent.name and path.parent.name.endswith("次")):
                continue
            time_source = continuation/"summary.json" if continuation is not None else path
            result = summary.get("settlement") or {}
            before = summary.get("lobby_bankroll_start") or {}
            after = summary.get("lobby_bankroll_return") or {}
            key = summary.get("recording")
            if (summary.get("room", "新贵场") != room or not key or not summary.get("settlement_frame")
                    or not summary.get("recording_verification", {}).get("readable")
                    or not all(type(value) is int for value in (before.get("wallet"), after.get("wallet"), result.get("my_delta")))
                    or after["wallet"]-before["wallet"] != result["my_delta"]):
                continue
            recordings[key] = (time_source.stat().st_mtime_ns, RealRound(f"{folder.name}/{path.parent.name}", summary))
    return [row for _, row in sorted(recordings.values(), key=lambda pair: pair[0])]


def elite_rounds(folders: tuple[Path, ...]) -> list[RealRound]:
    return verified_room_rounds(folders, "新贵场")


def clean_quote(summary: dict, cap: int) -> bool:
    bids = summary.get("model_bids", ())
    sent = [note for note in bids if note.get("button") == "确认出价" and note.get("status") == "已点出价按钮"]
    own = next((entry.get("amount") for entry in summary.get("last_visible_final_ranking", ())
                if entry.get("seat") == "1P"), None)
    if not sent:
        return own == 0
    if len(sent) != 1:
        return False
    target = sent[0].get("target")
    highest = sent[0].get("highest_before")
    return (type(target) is int and type(highest) is int and own == target <= cap
            and target == (highest or 0)+BargainRoundPolicy.STEP
            and sent[0].get("amount_before") == target
            and any(note.get("status") == "出价回执已确认" and note.get("target") == target for note in bids))


def recorded_top_price(summary: dict, *, step: int = BargainRoundPolicy.STEP, opening: int = BargainRoundPolicy.OPENING) -> int:
    ranks = summary.get("last_visible_final_ranking", ())
    prices = {row.get("seat"):row.get("amount") for row in ranks}
    result = summary.get("settlement") or {}
    if set(prices) != {"1P", "2P", "3P", "4P"} or any(
        type(price) is not int or price < 0 or (price != 0 and (price < opening or (price-opening) % step))
        for price in prices.values()
    ):
        return 0
    highest = max(prices.values())
    cost = result.get("winner_cost")
    return highest if type(cost) is int and cost >= highest else 0


def final_box_and_rivals(summaries):
    totals, rivals = [], []
    for summary in summaries:
        if type(value := (summary.get("settlement") or {}).get("box_value")) is int and value > 0:
            totals.append(value)
        prices = {row.get("seat"):row.get("amount") for row in summary.get("last_visible_final_ranking", ())}
        if all(type(prices.get(seat)) is int and prices[seat] >= 0 for seat in ("2P", "3P", "4P")):
            rivals.append(max(prices[seat] for seat in ("2P", "3P", "4P")))
    return tuple(totals), tuple(rivals)


def verified_value_errors(rounds: list[RealRound], calibration: Path | None) -> tuple[float, ...]:
    if calibration is None:
        return ()
    try:
        evidence = json.loads(calibration.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ()
    if evidence.get("场次") != "新贵场":
        return ()
    history = {row["match"]:row for row in evidence.get("回放样本", ())}
    errors = []
    for row in rounds:
        value = row.summary["settlement"].get("box_value")
        if type(value) is not int or value <= 0:
            continue
        if (earlier := history.get(row.key)) and earlier.get("target") == value:
            estimate = earlier.get("bounded")
        else:
            estimate = next((note["estimated_value"] for note in row.summary.get("model_bids", ())
                             if note.get("bid_number") == 1 and not note.get("exact_box_value")
                             and type(note.get("estimated_value")) is int), None)
        if type(estimate) in (int, float) and isfinite(estimate) and estimate > 0:
            errors.append(value-estimate)
    return tuple(sorted(errors[-64:])) if len(errors) >= 12 else ()


@lru_cache(maxsize=512)
def read_reply_delays(events: Path, opening: int, step: int) -> tuple[float, ...]:
    try:
        return _reply_delays(events, opening, step)
    except (OSError, ValueError):
        return ()


def _reply_delays(events: Path, opening: int, step: int) -> tuple[float, ...]:
    from mumu_bid_windows import counteroffer_samples, market_offer_trace

    trace = market_offer_trace(list(_event_rows(events)), opening, step)
    return tuple(row.delay for row in counteroffer_samples(trace or ()) if row.delay is not None)


def reply_delays_for_rounds(folders, rounds, opening, step, *, reuse_verified=False):
    by_name = {folder.name:folder for folder in folders}
    if reuse_verified and rounds:
        from mumu_recording_cache import RecordingCache, source_stamp

        source = Path(__file__)
        readers = (source, source.with_name("mumu_bid_windows.py"), source.with_name("mumu_recording_cache.py"))
        caches = {}
        delays = []
        for row in rounds:
            if row.summary.get("recording_continuation"):
                continue
            name, match = row.key.split("/", 1)
            folder = by_name[name]
            if name not in caches:
                caches[name] = RecordingCache(folder/".reply-delay-cache.json", readers,
                                              context=(opening, step, _fast_event_loads.__module__))
            cache = caches[name]
            events = folder/match/"events.jsonl"
            stamp = source_stamp((events,))
            values = cache.get(match, stamp)
            if values is None:
                try:
                    values = list(_reply_delays(events, opening, step))
                except (OSError, ValueError):
                    continue
                cache.put(match, stamp, values)
            delays.extend(values)
        for cache in caches.values():
            cache.flush()
        return tuple(delays)
    return tuple(delay for row in rounds if not row.summary.get("recording_continuation")
                 for name, match in (row.key.split("/", 1),)
                 for delay in read_reply_delays(by_name[name]/match/"events.jsonl",opening,step))


def lowest_verified_box(folders: tuple[Path, ...]) -> int | None:
    values = [value for row in elite_rounds(folders) if type(value := row.summary["settlement"].get("box_value")) is int and value > 0]
    for folder in folders:
        for path in folder.glob("第*局-第*次/summary.json"):
            try:
                summary = json.loads(path.read_text(encoding="utf-8"))
                result = summary.get("settlement") or {}
                image = summary.get("settlement_frame")
                value, cost, net = (result.get(key) for key in ("box_value", "winner_cost", "winner_net"))
                if (summary.get("room", "新贵场") == "新贵场" and image and path.with_name(image).is_file()
                        and summary.get("recording_verification", {}).get("readable")
                        and all(type(number) is int for number in (value, cost, net)) and value > 0 and value-cost == net):
                    values.append(value)
            except (OSError, ValueError):
                continue
    return min(values, default=None)


def below_box_cap(box_floor: int | None, entry_fee: int) -> int:
    if box_floor is None:
        return 0
    step = BargainRoundPolicy.STEP
    return max(0, (box_floor-entry_fee-1)//step*step)


def suggested_role(training: dict) -> str | None:
    results = (training.get("实盘限制下角色对照") or {}).get("结果", {})
    improvements = {}
    for name, result in results.items():
        paired = result.get("相对佩洛伊斯") or {}
        mean = paired.get("平均净增量")
        interval = paired.get("按盘面重采样95%区间") or ()
        if (name not in ("通用角色", "佩洛伊斯") and result.get("留出盘面数",0) >= 2
                and type(mean) in (int,float) and len(interval) == 2 and interval[0] > 0):
            improvements[name] = mean
    return max(improvements, key=improvements.__getitem__) if improvements else None


class EliteGuide:
    def __init__(self, encoder, weights, prior, catalog, base: int, cap: int, *, role: str = "通用角色",
                 opening: int = BargainRoundPolicy.OPENING, step: int = BargainRoundPolicy.STEP,
                 jump: int = BargainRoundPolicy.JUMP,
                 clue_auctions_trained: bool = False, clue_weights=None, totals: tuple[int, ...] = (), rival_prices=(),
                 reply_delays=(), reference_lower_only: bool = False, heterogeneous_aggression: bool = False,
                 value_errors: tuple[float, ...] = (), clue_review=None, model_digest: str | None = None,
                 reference_upper_retention: float = 0., forecast_width: float = 1.,
                 avoid_paid_outlines: bool = False, contested_clue_margin: float = 0., withdrawal_review=None,
                 purchase_order: str | None = None, grade_prior: EliteGradePrior | None = None,
                 grade_forecast: str | None = None, purchase_ranker=None):
        from mumu_clue_sim import RecordedClues
        from mumu_final_shadow import VisibleMatch
        from mumu_generic_selfplay import BargainValuePolicy

        self.visible = VisibleMatch(opening=opening, bid_step=step, bid_offsets=(0, step, jump), role=role)
        self.clues = RecordedClues(remember_board=True)
        self.agent = BargainValuePolicy(encoder, Random(0), 0, weights, cap, allow_paid_clues=True,
                                        allow_clue_auction=clue_auctions_trained, clue_weights=clue_weights,
                                        paid_margin_factor=contested_clue_margin, paid_margin_on_contested_clues=True,
                                        aggression=LIVE_PROFIT_AGGRESSION if heterogeneous_aggression else None)
        self.prior, self.catalog, self.base = prior, catalog, base
        self.totals = totals
        self.rival_prices = rival_prices
        self.reply_delays = reply_delays
        self.value_errors = value_errors
        self.model_digest = model_digest
        self.reference_lower_only = reference_lower_only
        self.reference_upper_retention = reference_upper_retention
        self.forecast_width = forecast_width
        self.avoid_paid_outlines = avoid_paid_outlines
        self.purchase_order = purchase_order
        self.grade_prior = grade_prior
        self.grade_forecast = grade_forecast
        self.purchase_ranker = purchase_ranker
        self.confirmed_z_floor = None
        self.clue_review = None
        self.clue_review_results = []
        self.last_clue_decision = {}
        self._reviewed_clue_positions = set()
        self.withdrawal_review = withdrawal_review
        self.withdrawal_review_results = []
        self._reviewed_followups = set()
        if clue_review is not None:
            digest, model, clue_head, trained, shadow_uses_aggression = clue_review
            shadow = BargainValuePolicy(encoder, Random(0), 0, model, cap, allow_paid_clues=True,
                                        allow_clue_auction=trained, clue_weights=clue_head,
                                        aggression=LIVE_PROFIT_AGGRESSION if shadow_uses_aggression else None)
            self.clue_review = digest, shadow

    def set_bid_style(self, aggression) -> None:
        if self.agent.bid_style is not None:
            self.agent.bid_style = aggression
        if self.clue_review is not None:
            _, shadow = self.clue_review
            if shadow.bid_style is not None:
                shadow.bid_style = aggression

    def observe(self, row: dict) -> None:
        self.visible.observe(row)
        if row.get("phase") != "最终拍卖" or row.get("auction_award"):
            stamp = row.get("seconds")
            self.clues.observe(row, at=stamp if type(stamp) in (int, float) else monotonic())
            self.confirmed_z_floor = None

    def box_values(self, row: dict, *, use_average_counts: bool = False,
                   average_count_hints: dict | None = None,
                   evidence_exponent: float = .5, conditional_average_counts: bool = False,
                   reference_upper_retention: float | None = None,
                   item_baseline_by_grade: bool = False) -> tuple[float, ...]:
        from mumu_clue_sim import ALL

        confirmed = tuple(self.clues.confirmed_numbers())
        exact = {value for scope, metric, value in confirmed
                 if scope == ALL and metric == "总价值" and isinstance(value,(int,float))}
        if len(exact) == 1:
            return (float(next(iter(exact))),)
        base = fmean(self.totals) if self.totals else self.base
        center, evidence = self.clues.estimate(self.visible.latest_board, base, self.prior, self.catalog,
                                               use_average_counts=use_average_counts,
                                               average_count_hints=average_count_hints,
                                               conditional_average_counts=conditional_average_counts,
                                               item_baseline_by_grade=item_baseline_by_grade)
        lo, hi = row.get("estimate") or (0, float("inf"))
        floor = self.clues.selector_price_floor(self.prior)
        if not self.reference_lower_only:
            if self.confirmed_z_floor is None:
                self.confirmed_z_floor = self.clues.confirmed_z_price_floor(self.prior)
            floor = max(floor, self.confirmed_z_floor)
        lo = max(lo, floor)
        if (observed := self.clues.whole_cell_value_bounds()) and lo <= observed[1]:
            # The average is rounded on screen. Keep each integer total consistent with it.
            lower, upper = observed
            return tuple(map(float, range(max(ceil(lo), lower), upper+1)))
        if self.reference_lower_only or floor > hi:
            hi = float("inf")
        offsets = (tuple(value-base for value in self.totals) if self.totals else
                   tuple(base*fraction for fraction in (-.65, -.30, 0, .30, .65)))
        scale = max(1, evidence)**evidence_exponent
        values = tuple(max(lo, center+offset/scale) for offset in offsets)
        # The displayed reference upper value can fall below the full settlement.
        # Shrink estimates above it while preserving a distribution for the unseen items.
        retention = self.reference_upper_retention if reference_upper_retention is None else reference_upper_retention
        values = tuple(value if value <= hi else hi + retention*(value-hi) for value in values)
        values = rescale_forecast(values, self.forecast_width, lo)
        if self.grade_prior is not None and self.grade_forecast in ("conditioned", "mixed"):
            values = blend_grade_price(values, self.grade_prior.samples(confirmed), self.grade_forecast,
                                       floor=lo, upper=hi, retention=retention)
        return values

    def grade_return_values(self, row: dict, values: tuple[float, ...]) -> tuple[float, ...]:
        if self.grade_prior is None or len(values) < 2:
            return values
        lower, upper = row.get("estimate") or (0, float("inf"))
        lower = max(lower, self.confirmed_z_floor or 0, self.clues.selector_price_floor(self.prior))
        if self.reference_lower_only or lower > upper:
            upper = float("inf")
        projected = blend_grade_price(values, self.grade_prior.samples(self.clues.confirmed_numbers()), "conditioned",
                                      floor=lower, upper=upper, retention=self.reference_upper_retention)
        if self.grade_forecast == "upside_return" and fmean(projected) <= fmean(values):
            return values
        return projected

    def reference_cap_candidate(self, row: dict, values: tuple[float, ...]) -> tuple[float, ...]:
        if self.reference_upper_retention or not reference_cap_collapsed(row, values):
            return ()
        wider = self.box_values(row, reference_upper_retention=.5)
        return retain_reference_samples(wider, values) if wider != values else ()

    def wider_risk_values(self, row: dict, values: tuple[float, ...], width: float) -> tuple[float, ...]:
        if len(values) == 1 or self.clues.whole_cell_value_bounds() is not None:
            return values
        lower, _ = row.get("estimate") or (0, float("inf"))
        floor = max(lower, self.clues.selector_price_floor(self.prior), self.confirmed_z_floor or 0)
        return rescale_forecast(values, width, floor)

    def accepts(self, row: dict, target: int, cash: int, spent: int, attempts: int) -> bool:
        from mumu_generic_selfplay import FINAL, PASS

        estimate, evidence = self.clues.estimate(self.visible.latest_board, self.base, self.prior, self.catalog)
        legal = {PASS:0, **{action:target+offset for action,offset in enumerate(self.visible.bid_offsets, FINAL)
                           if target+offset <= cash}}
        view = self.visible.priced_view(row, self.catalog, estimate, evidence, cash, spent, attempts, legal)
        return self.agent(view) == FINAL

    def choose_clue(self, row: dict, offers: dict[int, int], *, attempts: int,
                    base_prices: dict[int, int] | None = None) -> int:
        from mumu_clue_sim import ClueRule
        from mumu_generic_selfplay import Card, PASS, normalized_purchase, without_paid_outlines

        cash, spent = row.get("wallet"), row.get("this_round_spent")
        if type(cash) is not int or type(spent) is not int:
            self.last_clue_decision = {}
            return PASS
        by_slot = {card["slot"]:card for card in row.get("clues", ())}
        rules = {slot:ClueRule.read(card["clue"]) for slot,card in by_slot.items()}
        neutral = ClueRule((), None, (), None, None, None, None, None, None)
        price_by_slot = base_prices or {}
        cards = tuple(Card(rules.get(slot) or neutral, price_by_slot.get(slot, item.get("displayed_price") or 0),
                           item.get("stars"))
                      for slot in (1, 2, 3) for item in (by_slot.get(slot, {}),))
        legal = {PASS:0, **{action:price for action,price in offers.items()
                           if price <= cash and rules.get((action-1)%3+1) is not None}}
        estimate, evidence = self.clues.estimate(self.visible.latest_board, self.base, self.prior, self.catalog)
        remembered = self.clues.board_memory if row["phase"] == "线索购买" else None
        view = self.visible.priced_view(row, self.catalog, estimate, evidence, cash, spent, attempts, legal, cards=cards,
                                        remembered_outlines=remembered)
        if self.avoid_paid_outlines:
            view = without_paid_outlines(view)
        skipped = sorted(legal.keys() - view.legal_prices.keys())
        legal = view.legal_prices
        scores = {}
        purchase_scores = {}
        actual = self.agent(view, scores_out=scores)
        if view.phase == 0 and self.purchase_order is not None:
            from mumu_clue_observer import purchase_rush_detected

            scored = {}
            purchase = replace(view, prioritize_free_clues=purchase_rush_detected(row))
            actual = normalized_purchase(purchase, self.agent, actual, mode=self.purchase_order, scores_out=scored)
            if self.purchase_ranker is not None:
                actual = self.purchase_ranker.choose(purchase, actual, scores_out=purchase_scores)
            scores = scored or scores
        self.last_clue_decision = {"estimate":round(estimate), "evidence":round(evidence, 3), "turns_left":view.turns_left,
                                   "board_item_count":len(view.board),
                                   "legal":{action:legal[action] for action in self.agent.available_actions(view)}}
        if scores:
            self.last_clue_decision["model_scores"] = scores
        if purchase_scores:
            self.last_clue_decision["purchase_rank_scores"] = {
                slot: round(value, 6) for slot, value in purchase_scores.items()
            }
        if skipped:
            self.last_clue_decision["skipped_paid_outline_actions"] = skipped
        if self.clue_review is not None:
            digest, shadow = self.clue_review
            key = view.round, view.phase, spent, tuple(legal.items())
            if key not in self._reviewed_clue_positions:
                self._reviewed_clue_positions.add(key)
                alternative = shadow(view)
                self.clue_review_results.append({"round":view.round, "phase":row.get("phase"), "model":digest,
                    "current_model":self.model_digest,
                    "current_aggression":self.agent.bid_style.level if self.agent.bid_style else view.aggression,
                    "candidate_aggression":shadow.bid_style.level if shadow.bid_style else view.aggression,
                    "current_action":actual, "candidate_action":alternative,
                    "current_cost":legal[actual], "candidate_cost":legal[alternative]})
        if self.withdrawal_review is not None and view.phase == 2 and 4 <= actual <= 6:
            from mumu_clue_withdrawal import withdrawal_features

            key = view.round, actual, legal[actual]
            if key not in self._reviewed_followups:
                self._reviewed_followups.add(key)
                if (features := withdrawal_features(view, actual)) is not None:
                    digest, model = self.withdrawal_review
                    delta = round(float(model.predict([features])[0])*self.visible.bid_step)
                    self.withdrawal_review_results.append({"round":view.round, "slot":actual-3, "price":legal[actual],
                        "model":digest, "continue_minus_withdraw":delta, "candidate_would_withdraw":delta <= 0})
        return actual


class PublicClueRollout:
    def __init__(self, config: Path, active: Path):
        self.data = json.loads(config.read_text(encoding="utf-8"))
        self.folders = (active.resolve(),)
        self.digest = None
        self.parts = None
        self.maximize_profit = self.data.get("maximize_profit", False)
        self.clue_review = Path(path) if (path := self.data.get("clue_review_release")) else None
        self.review_parts = None

    def rounds(self) -> list[RealRound]:
        return verified_room_rounds(self.folders, "大众场")

    def guide(self, history: Path, role: str, *, trial_model: Path | None = None) -> EliteGuide:
        from mumu_auction import BID_JUMP, BID_STEP

        candidate = read_model_release(Path(self.data["release"])) if trial_model is None else None
        model = trial_model or (Path(candidate["model"]) if candidate else public_initial_model(self.data))
        digest = candidate["model_sha256"] if candidate else sha256(model.read_bytes()).hexdigest()
        if digest != self.digest:
            import torch
            from mumu_box_value import CATALOG_PATH, read_catalog
            from mumu_generic_selfplay import checkpoint_clue_model, load_weights, match_context, recorded_room_context, weight_arrays
            from mumu_role_learning import RoleEncoder

            saved = torch.load(model, map_location="cpu", weights_only=True)
            audit = Path(self.data["layout_audit"])
            if candidate or trial_model is not None:
                make, training, _, encoder, _ = recorded_room_context(list(self.folders), Path(self.data["room_prices"]),
                                                                      audit, coin_scale=saved.get("coin_scale"))
            else:
                make, training, _, encoder = match_context(history, audit, None)
            sample = next(world for board in training if (world := make(board, 0, recorded=True)) is not None)
            if saved["schema"] == 2:
                encoder = RoleEncoder(encoder.categories, coin_scale=encoder.coin_scale)
            self.parts = (encoder, weight_arrays(load_weights(model, encoder, "大众场")), sample.prior,
                          read_catalog(CATALOG_PATH), sample.mean)
            self.auctions_trained = bool(saved.get("clue_auctions_trained", not (candidate or trial_model)))
            self.heterogeneous_aggression = bool(saved.get("heterogeneous_aggression"))
            self.clue_weights = weight_arrays(extra) if (extra := checkpoint_clue_model(saved)) is not None else None
            summaries = (json.loads(path.read_text(encoding="utf-8")) for path in history.glob("第*局-第*次/summary.json"))
            self.box_stats = final_box_and_rivals(summaries) if self.maximize_profit else ((), ())
            self.digest = digest
        if self.clue_review is not None and self.review_parts is None:
            try:
                self.review_parts = load_clue_review(self.clue_review, self.parts[0], "大众场")
            except (OSError, ValueError, KeyError, RuntimeError):
                self.clue_review = None
        return EliteGuide(*self.parts, 300_000, role=role, opening=DEFAULT_OPENING, step=BID_STEP, jump=BID_JUMP,
                          clue_auctions_trained=self.auctions_trained, clue_weights=self.clue_weights,
                          totals=self.box_stats[0], rival_prices=self.box_stats[1],
                          reference_lower_only=self.maximize_profit, heterogeneous_aggression=self.heterogeneous_aggression,
                          clue_review=self.review_parts, model_digest=self.digest)


class EliteRollout:
    def __init__(self, config: Path, active: Path):
        self.data = json.loads(config.read_text(encoding="utf-8"))
        self.folders = tuple(dict.fromkeys([active.resolve(), *(Path(p).resolve() for p in self.data["recordings"])]))
        self.active = active
        self.cached_digest = None
        self.clue_auctions_trained = False
        self.clue_weights = None
        self.parts = None
        self.maximize_profit = self.data.get("maximize_profit", False)
        self.guard_first_bid = bool(self.data.get("guard_first_bid", False))
        self.restrict_final_bid = self.data.get("restrict_final_bid", True)
        self.reference_upper_retention = self.data.get("reference_upper_retention", 0.)
        self.forecast_width = self.data.get("forecast_width", 1.)
        self.purchase_order = self.data.get("purchase_order")
        if self.purchase_order not in (None, "averaged", "canonical", "vote"):
            raise ValueError("线索选购排序必须是 averaged、canonical 或 vote")
        self.purchase_ranker = None
        self.purchase_ranker_config = self.data.get("purchase_ranker")
        if self.purchase_ranker_config:
            if self.purchase_order is None:
                raise ValueError("启用同价内容评分时需要指定不依赖卡位的选购规则")
            artifact = Path(self.purchase_ranker_config["path"]).read_bytes()
            self.purchase_ranker_artifact = json.loads(artifact)
            self.purchase_ranker_digest = sha256(artifact).hexdigest()
        self.grade_forecast = self.data.get("grade_forecast")
        if self.grade_forecast not in (None, "mixed", "conditioned", "conditioned_return", "upside_return"):
            raise ValueError("未识别品质件数估值规则")
        if (type(self.reference_upper_retention) not in (int, float)
                or not 0 <= self.reference_upper_retention <= 1):
            raise ValueError("参考估值上界的保留比例须介于 0 到 1")
        if type(self.forecast_width) not in (int, float) or not isfinite(self.forecast_width) or self.forecast_width <= 0:
            raise ValueError("估值分布宽度倍率须为正有限数值")
        self.calibration = Path(path) if (path := self.data.get("valuation_calibration")) else None
        self.clue_review = Path(path) if (path := self.data.get("clue_review_release")) else None
        self.review_parts = None
        self.require_floor = self.data.get("below_recorded_box_value", False) and not self.maximize_profit
        self.withdrawal_review_path = Path(path) if (path := self.data.get("clue_withdrawal_review")) else None
        self.withdrawal_review_key = None
        self.withdrawal_review = None
        self.entry_fee = (json.loads(Path(self.data["room_prices"]).read_text(encoding="utf-8"))["entry_fee"]
                          if self.require_floor or self.maximize_profit else 0)

    def avoids_paid_outlines(self, role: str) -> bool:
        roles = self.data.get("avoid_paid_outlines_for")
        return role in roles if isinstance(roles, list) else isinstance(roles, str) and role == roles

    def status(self, cap: int, journal: list[dict]) -> tuple[int | None, dict | None, dict]:
        rounds = elite_rounds(self.folders)
        pinned_release = self.data.get("live_release")
        release = Path(pinned_release or self.data["release"])
        full_release = len(rounds) >= 20 and release.is_file()
        pilot_release = self.data.get("pilot_release") if not pinned_release else None
        if not full_release and pilot_release:
            release = Path(pilot_release)
        records_by_key = {row.key:row.summary for row in rounds}
        historical_cap = max((recorded_top_price(row.summary) for row in rounds[:60]), default=0) if len(rounds) >= 60 and not self.maximize_profit else 0
        box_floor = lowest_verified_box(self.folders) if self.require_floor else None
        cap = historical_cap or cap
        floor_cap = below_box_cap(box_floor, self.entry_fee) if self.require_floor else None

        def effective(limit: int) -> int:
            return limit if floor_cap is None else min(limit, floor_cap)

        status = {"verified_elite_completed":len(rounds), "next_elite_round":len(rounds)+1,
                  "trained_model":None, "clean_pilot_rounds":0, "historical_cap":historical_cap or None,
                  "stage_cap":cap, "recorded_box_floor":box_floor, "cap":effective(cap),
                  "awaiting_training":len(rounds) >= 20}
        if self.maximize_profit:
            status.update(cap=None, stage_cap=None, bid_objective="平均净收益", awaiting_training=False,
                          lowest_bid_shortcut=False, bid_prefill_extra_seconds=PREFILL_BID_BUFFER_SECONDS,
                          bid_verified_rank_frames=2,
                          lead_prefill_enabled=self.data.get("prepare_while_leading", False) is True,
                          leading_prefill_steps=self.data.get("leading_prefill_steps", 1),
                          lead_prefill_requires_rival=True,
                          reference_upper_retention=self.reference_upper_retention,
                          forecast_width=self.forecast_width)
        if not (full_release or pilot_release) or not release.is_file():
            return status["cap"], None, status
        candidate = read_model_release(release)
        if candidate is None:
            return status["cap"], None, status
        training = set(candidate["completed_real_rounds_at_training"])
        verified_training = len(training & records_by_key.keys())
        if verified_training < (20 if full_release else 1):
            return status["cap"], None, status
        digest = candidate["model_sha256"]
        pilots = 0
        for row in journal if not self.maximize_profit else ():
            observed = row.get("elite_rollout", {})
            if (row.get("event") != "开始一局" or not observed.get("trained_model")
                    or (observed.get("model_stage") == "提前试用") == full_release):
                continue
            summary = records_by_key.get(f"{self.active.name}/{row['folder']}")
            if summary is not None:
                pilots = pilots+1 if clean_quote(summary, row["elite_rollout"]["cap"]) else 0
                if full_release and pilots >= 9:
                    break
        if historical_cap:
            cap = historical_cap
        elif full_release and len(rounds)+1 >= 30 and pilots >= 9:
            cap = 3_000_000
        status.update(trained_model=digest, model_stage=f"{verified_training}局续训" if full_release else "提前试用",
                      verified_rounds_in_model=verified_training,
                      clean_pilot_rounds=pilots, stage_cap=None if self.maximize_profit else cap,
                      cap=None if self.maximize_profit else effective(cap),
                      awaiting_training=len(rounds) >= 20 and not full_release and not self.maximize_profit,
                      suggested_role=candidate.get("suggested_role") if full_release else None)
        return status["cap"], candidate, status

    def policy(self, cap: int, journal: list[dict], *, role: str = "通用角色") -> tuple[BargainRoundPolicy, dict]:
        cap, candidate, status = self.status(cap, journal)
        if candidate is None:
            if self.maximize_profit:
                return ProfitRoundPolicy(None, opening=BargainRoundPolicy.OPENING, step=BargainRoundPolicy.STEP,
                                         jump=BargainRoundPolicy.JUMP, entry_fee=self.entry_fee,
                                         guard_first_bid=self.guard_first_bid, restrict_final_bid=self.restrict_final_bid), status
            return BargainRoundPolicy(cap, box_floor=status["recorded_box_floor"], entry_fee=self.entry_fee), status
        if status["trained_model"] != self.cached_digest:
            import torch

            from mumu_box_value import CATALOG_PATH, read_catalog
            from mumu_generic_selfplay import checkpoint_clue_model, load_weights, recorded_room_context, weight_arrays

            make_match, training, _, encoder, info = recorded_room_context(
                list(self.folders), Path(self.data["room_prices"]), Path(self.data["layout_audit"]), reuse_audits=True)
            first = make_match(training[0], 0, recorded=True)
            path = Path(candidate["model"])
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            self.clue_auctions_trained = bool(checkpoint.get("clue_auctions_trained"))
            self.heterogeneous_aggression = bool(checkpoint.get("heterogeneous_aggression"))
            self.clue_weights = weight_arrays(extra) if (extra := checkpoint_clue_model(checkpoint)) is not None else None
            if checkpoint["schema"] == 2:
                from mumu_role_learning import RoleEncoder

                encoder = RoleEncoder(encoder.categories, coin_scale=encoder.coin_scale)
            network = load_weights(path, encoder, "新贵场")
            self.parts = (encoder, weight_arrays(network), first.prior, read_catalog(CATALOG_PATH), info["盲盒估值先验"])
            self.cached_digest = status["trained_model"]
        if self.clue_review is not None and self.review_parts is None:
            try:
                self.review_parts = load_clue_review(self.clue_review, self.parts[0], "新贵场")
            except (OSError, ValueError, KeyError, RuntimeError):
                self.clue_review = None
        rounds = elite_rounds(self.folders) if self.maximize_profit else ()
        totals, rivals = final_box_and_rivals(row.summary for row in rounds)
        delays = reply_delays_for_rounds(self.folders, rounds, BargainRoundPolicy.OPENING, BargainRoundPolicy.STEP,
                                        reuse_verified=True)
        avoid_paid_outlines = self.avoids_paid_outlines(role)
        status["avoid_paid_outline_purchase"] = avoid_paid_outlines
        status["grade_forecast"] = self.grade_forecast
        ranker = None
        if self.purchase_ranker_config:
            artifact = self.purchase_ranker_artifact
            if (artifact["base_sha256"] == self.cached_digest and artifact["room"] == "新贵场"
                    and artifact["role"] == role and artifact["step"] == BargainRoundPolicy.STEP):
                if self.purchase_ranker is None:
                    from mumu_clue_purchase_rank import PurchaseRanker

                    model = artifact["models"][self.purchase_ranker_config["model"]]
                    self.purchase_ranker = PurchaseRanker(model, artifact["step"],
                                                          matching_draws_only=artifact["matching_draws_only"])
                ranker = self.purchase_ranker
                status["purchase_ranker"] = {"variant": self.purchase_ranker_config["model"],
                                             "sha256": self.purchase_ranker_digest}
        purchase_order = self.purchase_order if not self.purchase_ranker_config or ranker is not None else None
        status["purchase_order"] = purchase_order
        key = self.cached_digest, role
        if self.withdrawal_review_path is not None and self.withdrawal_review_key != key:
            from mumu_clue_withdrawal import load_withdrawal_review

            self.withdrawal_review_key = key
            try:
                self.withdrawal_review = load_withdrawal_review(self.withdrawal_review_path, *key)
            except (OSError, ValueError, KeyError, TypeError, EOFError, RuntimeError):
                self.withdrawal_review = None
        if self.withdrawal_review is not None:
            status["clue_withdrawal_review_model"] = self.withdrawal_review[0]
        guide = EliteGuide(*self.parts, cap or 0, role=role, totals=totals, rival_prices=rivals,
                           clue_auctions_trained=self.clue_auctions_trained, clue_weights=self.clue_weights,
                           reply_delays=delays, heterogeneous_aggression=self.heterogeneous_aggression,
                           value_errors=verified_value_errors(rounds, self.calibration), clue_review=self.review_parts,
                           model_digest=self.cached_digest,
                           reference_upper_retention=self.reference_upper_retention if self.maximize_profit else 0.,
                           forecast_width=self.forecast_width if self.maximize_profit else 1.,
                           avoid_paid_outlines=avoid_paid_outlines, withdrawal_review=self.withdrawal_review,
                           purchase_order=purchase_order, grade_forecast=self.grade_forecast, purchase_ranker=ranker,
                           grade_prior=EliteGradePrior(row.summary for row in rounds) if self.grade_forecast else None)
        if self.maximize_profit:
            return ProfitRoundPolicy(guide, opening=BargainRoundPolicy.OPENING, step=BargainRoundPolicy.STEP,
                                     jump=BargainRoundPolicy.JUMP, entry_fee=self.entry_fee,
                                     guard_first_bid=self.guard_first_bid,
                                     prepare_while_leading=status["lead_prefill_enabled"],
                                     leading_prefill_steps=status["leading_prefill_steps"],
                                     restrict_final_bid=self.restrict_final_bid), status
        return BargainRoundPolicy(cap, guide=guide,
                                  box_floor=status["recorded_box_floor"], entry_fee=self.entry_fee), status


def main() -> None:
    from mumu_live_batch import read_journal

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--active", type=Path, required=True)
    parser.add_argument("--publish-model", type=Path)
    parser.add_argument("--training-report", type=Path)
    parser.add_argument("--pilot", action="store_true", help="将用户指定的下一局试用模型发布到试用入口")
    args = parser.parse_args()
    progress = EliteRollout(args.config, args.active)
    recordings = [row.key for row in elite_rounds(progress.folders)]
    if bool(args.publish_model) != bool(args.training_report):
        parser.error("发布须同时指定续训模型和训练报告")
    if args.publish_model:
        training = json.loads(args.training_report.read_text(encoding="utf-8"))
        trained_rounds = set(training.get("训练时已核实的新贵场真机局", ()))
        verified = len(trained_rounds & set(recordings))
        training_cap = training.get("捡漏训练上限")
        objective_ok = (training.get("平均净收益目标") is True if progress.maximize_profit else
                        type(training_cap) is int and training_cap > 0 and (verified >= 30 or training_cap == 2_000_000)
                        and (not progress.require_floor or training.get("历史最低盒值限制")))
        if (verified < (1 if args.pilot else 20) or not training.get("续训起点")
                or not objective_ok):
            parser.error("发布报告须包含达到本阶段要求的真机录像和对应目标的续训记录")
        release = Path(progress.data["pilot_release"] if args.pilot else progress.data["release"])
        publish_model(release, args.publish_model.resolve(), trained_rounds, suggested_role(training))
    _, _, status = progress.status(2_000_000, read_journal(args.active/"batch.jsonl"))
    status["verified_recordings"] = recordings
    print(json.dumps(status, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
