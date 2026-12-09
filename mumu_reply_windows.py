"""Measure the chance of another visible bid before an auction deadline."""

from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
import json
from math import exp, expm1, log
from pathlib import Path
from random import Random
from statistics import fmean

from mumu_bid_windows import LeadHistory, MarketTrace, read_market_trace
from mumu_box_value import complete_settlement
from mumu_opponent_replies import BIDDER_HISTORY_MODE, ReplyCase, ReplyProfile, market_cases


class TimedReplyProfile(ReplyProfile):
    def __init__(self, cases: list[ReplyCase], mode: str = "price_clock", *, price_breaks: tuple[int, ...] | None = None):
        super().__init__(cases, mode, price_breaks=price_breaks)
        self.delays = {key: sorted(reply.delay for reply in rows if reply.delay is not None)
                       for key, rows in self.replies.items()}

    def chance(self, price: int, clock: int | None, bidders: int, elapsed: float, available: float,
               history: LeadHistory | None = None) -> float:
        if available <= 0:
            return 0.
        window_end = elapsed + available
        probability = 0.
        for key, strength in self.keys(price, clock, bidders, history):
            delays = self.delays.get(key, ())
            observed, _ = self.counts.get(key, (0, 0))
            earlier = bisect_right(delays, elapsed)
            reply_in_window = bisect_right(delays, window_end) - earlier
            # Quiet leads stay in the risk set at every elapsed time until the current countdown expires.
            probability = (reply_in_window + strength * probability) / (observed - earlier + strength)
        return probability


@dataclass(frozen=True)
class ReplySurvival:
    """A product-limit curve from observed replies and countdown expirations."""

    ends: tuple[float, ...]
    reply_times: tuple[float, ...]
    survival: tuple[float, ...]

    @classmethod
    def fit(cls, observations: list[tuple[float, bool]]) -> ReplySurvival:
        ends = tuple(sorted(delay for delay, _ in observations))
        events = Counter(delay for delay, replied in observations if replied)
        probability = 1.
        survival = []
        for delay, count in sorted(events.items()):
            # Replies at the same timestamp are counted before censored observations leave.
            risk_set = len(ends)-bisect_left(ends, delay)
            probability *= (risk_set-count)/risk_set
            survival.append(probability)
        return cls(ends, tuple(sorted(events)), tuple(survival))

    def after(self, seconds: float) -> float:
        index = bisect_right(self.reply_times, seconds)-1
        return self.survival[index] if index >= 0 else 1.

    def conditional(self, elapsed: float, available: float) -> tuple[float, int]:
        at_risk = len(self.ends)-bisect_right(self.ends, elapsed)
        prior = self.after(elapsed)
        probability = 1-self.after(elapsed+available)/prior if prior else 0.
        return probability, at_risk


class CensoredReplyProfile(ReplyProfile):
    def __init__(self, cases: list[ReplyCase], mode: str, *, price_breaks: tuple[int, ...]):
        super().__init__(cases, mode, price_breaks=price_breaks)
        grouped = defaultdict(list)
        for case in cases:
            if case.reply is not None and case.reply.delay is not None:
                observation = case.reply.delay, True
            elif type(case.clock) is int and case.clock > 0:
                observation = float(case.clock), False
            else:
                continue
            for key, _ in self.keys(case.price, case.clock, case.bidders, case.history):
                grouped[key].append(observation)
        self.curves = {key:ReplySurvival.fit(cases) for key, cases in grouped.items()}

    def chance(self, price: int, clock: int | None, bidders: int, elapsed: float, available: float,
               history: LeadHistory | None = None) -> float:
        if available <= 0:
            return 0.
        probability = 0.
        for key, strength in self.keys(price, clock, bidders, history):
            if curve := self.curves.get(key):
                estimate, supported = curve.conditional(elapsed, available)
                probability = (supported*estimate + strength*probability)/(supported+strength)
        return probability


@dataclass(frozen=True)
class BlendedReplyProfile:
    """Combine absolute-price and box-relative response curves for the simulator."""

    absolute: CensoredReplyProfile
    relative: CensoredReplyProfile
    box_value: int

    def chance(self, price: int, clock: int, bidders: int, elapsed: float, available: float) -> float:
        share = round(1_000_000 * price / self.box_value)
        absolute = self.absolute.chance(price, clock, bidders, elapsed, available)
        relative = self.relative.chance(share, clock, bidders, elapsed, available)
        return (absolute + relative) / 2


class ReplyHazardProfile:
    """Estimate follow-up rates over short segments of the auction timer."""

    starts = (0., 1., 2., 3., 5., 8., 12.)
    ends = (*starts[1:], float("inf"))

    def __init__(self, weights: tuple[float, ...], segment_rates: tuple[float, ...], with_history: bool):
        self.weights, self.segment_rates = weights, segment_rates
        self.with_history = with_history

    @staticmethod
    def features(case: ReplyCase, with_history: bool) -> list[float]:
        features = [log(case.price), case.clock or 0, min(3, case.bidders)]
        if with_history:
            features.extend((case.history.recent_quotes, case.history.previous_jump is True))
        return features

    @classmethod
    def fit_pair(cls, cases: list[ReplyCase]) -> tuple[ReplyHazardProfile, ReplyHazardProfile] | None:
        import numpy as np
        from sklearn.linear_model import PoissonRegressor
        from sklearn.preprocessing import StandardScaler

        usable = [case for case in cases if type(case.clock) is int and case.clock > 0 and case.history is not None]
        exposures, observed, intervals, quotes = [], [], [], []
        for index, case in enumerate(usable):
            delay = case.reply.delay if case.reply is not None else None
            end = delay if delay is not None else case.clock
            for interval, (left, right) in enumerate(zip(cls.starts, cls.ends, strict=True)):
                if end <= left:
                    break
                exposures.append(min(end, right)-left)
                observed.append(delay is not None and delay <= right)
                intervals.append(interval)
                quotes.append(index)

        if len(usable) < 30 or sum(observed) < 10 or sum(observed) == len(usable):
            return None
        exposure = np.asarray(exposures)
        time_features = np.eye(len(cls.starts))[intervals]
        profiles = []
        for with_history in (False, True):
            features = [cls.features(case, with_history) for case in usable]
            scaler = StandardScaler().fit(features)
            rows = np.column_stack((time_features, scaler.transform(features)[quotes]))
            model = PoissonRegressor(alpha=.02, max_iter=300)
            model.fit(rows, np.asarray(observed)/exposure, sample_weight=exposure)
            size = len(cls.starts)
            weights = model.coef_[size:]/scaler.scale_
            intercept = model.intercept_ - sum(weights*scaler.mean_)
            rates = np.exp(intercept + model.coef_[:size])
            profiles.append(cls(tuple(weights.tolist()), tuple(rates.tolist()), with_history))
        return profiles[0], profiles[1]

    def chance(self, case: ReplyCase, elapsed: float, available: float) -> float:
        if available <= 0:
            return 0.
        quote = self.features(case, self.with_history)
        multiplier = exp(sum(weight*feature for weight,feature in zip(self.weights, quote, strict=True)))
        window_end = elapsed + available
        integral = sum(rate*max(0, min(right, window_end)-max(left, elapsed))
                       for rate,left,right in zip(self.segment_rates, self.starts, self.ends, strict=True))
        return -expm1(-integral*multiplier)


@dataclass(frozen=True)
class RecordedReplies:
    identity: str
    timestamp: int
    own_bid: int
    cases: tuple[ReplyCase, ...]
    trace: MarketTrace | None = None


@lru_cache(maxsize=1024)
def _read_round(path: Path, stamp: int, room: str, legacy_room: str | None, opening: int, step: int
                ) -> RecordedReplies | None:
    try:
        summary = json.loads(path.read_text(encoding="utf-8"))
        result = summary.get("settlement") or {}
        evidence = summary.get("settlement_frame")
        if (summary.get("room", legacy_room) != room or not complete_settlement(result)
                or not evidence or not path.with_name(Path(evidence).name).is_file()):
            return None
        ranks = {row["seat"]:row["amount"] for row in summary["last_visible_final_ranking"]}
        seats = tuple(f"{seat}P" for seat in range(1, 5))
        if (set(ranks) != set(seats) or any(type(value) is not int or value < 0 for value in ranks.values())
                or (max(ranks.values()) > 0 and (result.get("winner_cost") or 0) < max(ranks.values()))):
            return None
        rows = [json.loads(line) for line in path.with_name("events.jsonl").read_text(encoding="utf-8").splitlines()]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    market = read_market_trace(rows, opening, step, include_own=True)
    if market is None or market.opening_timer is None:
        return None
    captured = [0] * 4
    for quote in market.offers:
        captured[quote.seat] = quote.price
    if tuple(captured) != tuple(ranks[seat] for seat in seats):
        return None
    identity = f"{path.parent.parent.name}/{path.parent.name}"
    return RecordedReplies(identity, stamp, captured[0], market_cases(identity, market.offers, step=step, opening=opening), market)


def room_replies(folders: tuple[Path, ...], room: str, opening: int, step: int, *, legacy: Path | None = None
                 ) -> list[RecordedReplies]:
    recordings = []
    for folder in dict.fromkeys(folder.resolve() for folder in folders):
        for path in folder.glob("第*局-第*次/summary.json"):
            try:
                stamp = path.stat().st_mtime_ns
            except OSError:
                continue
            case = _read_round(path, stamp, room, room if folder == legacy else None, opening, step)
            if case is not None and case.cases:
                recordings.append(case)
    return sorted(recordings, key=lambda case:(case.timestamp, case.identity))


def reply_cohorts(recordings: list[RecordedReplies]) -> dict[str, list[ReplyCase]]:
    return {"等待时的对手领先":[case for row in recordings if not row.own_bid for case in row.cases],
            "我方领先":[case for row in recordings for case in row.cases if case.lead_seat == 0]}


def fit_profile(cases: list[ReplyCase], mode: str, *, censor_deadline: bool = False) -> TimedReplyProfile | CensoredReplyProfile:
    prices = sorted(case.price for case in cases)
    thresholds = tuple(dict.fromkeys(prices[len(prices)*index//3] for index in (1, 2)))
    profile = CensoredReplyProfile if censor_deadline else TimedReplyProfile
    return profile(cases, mode, price_breaks=thresholds)


def calibrated_pair(recordings: list[RecordedReplies]) -> tuple[TimedReplyProfile, TimedReplyProfile] | None:
    cohorts = tuple(reply_cohorts(recordings).values())
    if any(len(cases) < 8 for cases in cohorts):
        return None
    wait, bid = (fit_profile(cases, "price_clock" if len(cases) >= 120 else "global") for cases in cohorts)
    return wait, bid


def windows(cases: list[ReplyCase], *, elapsed: float, horizon: float):
    for case in cases:
        delay = case.reply.delay if case.reply is not None else None
        if delay is None or delay > elapsed:
            yield case, float(delay is not None and delay <= elapsed + horizon)


def assess(cases, choices, *, elapsed: float, horizon: float, baseline: str = "只用已发生跟价的耗时"):
    rows = list(windows(cases, elapsed=elapsed, horizon=horizon))
    if not rows:
        return {}
    predictions = {name: [prediction(case, elapsed, horizon) for case, _ in rows]
                   for name, prediction in choices.items()}
    actual = [event for _, event in rows]
    by_round = defaultdict(list)
    for index, (case, _) in enumerate(rows):
        by_round[case.recording].append(index)
    results = {}
    baseline_errors = [(forecast-event)**2 for forecast, event in zip(predictions[baseline], actual, strict=True)]
    for name, predicted in predictions.items():
        error = [(forecast-event)**2 for forecast, event in zip(predicted, actual, strict=True)]
        delta = [fmean(error[i]-baseline_errors[i] for i in indices) for indices in by_round.values()]
        rng = Random(4859)
        interval = sorted(fmean(rng.choices(delta, k=len(delta))) for _ in range(1500))
        results[name] = {"平均预测":round(fmean(predicted), 4), "Brier误差":round(fmean(error), 5),
                         "按桌等权Brier误差":round(fmean(fmean(error[i] for i in indices)
                                                       for indices in by_round.values()), 5),
                         "按桌等权误差变化":round(fmean(delta), 5),
                         ("相对只看跟价耗时误差变化95%区间" if baseline == "只用已发生跟价的耗时"
                          else "相对基准误差变化95%区间"):[round(interval[37], 5), round(interval[1462], 5)]}
    return {"窗口数":len(rows), "盘面数":len(by_round), "实际跟价率":round(fmean(actual), 4), "结果":results}


def assess_focal_value_replies(cases: list[ReplyCase], box_values: dict[str, int],
                               absolute: CensoredReplyProfile, relative: CensoredReplyProfile) -> dict:
    """Score simulated opponent response on documented leads in disjoint recordings."""
    leads = [case for case in cases if case.lead_seat == 0 and type(case.clock) is int and case.clock > 0
             and box_values.get(case.recording, 0) > 0]
    blended = {key:BlendedReplyProfile(absolute, relative, box_values[key]) for key in {case.recording for case in leads}}

    def absolute_chance(case, elapsed, horizon):
        return absolute.chance(case.price, case.clock, case.bidders, elapsed, min(horizon, case.clock))

    def relative_chance(case, elapsed, horizon):
        share = round(1_000_000 * case.price / box_values[case.recording])
        return relative.chance(share, case.clock, case.bidders, elapsed, min(horizon, case.clock))

    def blended_chance(case, elapsed, horizon):
        return blended[case.recording].chance(case.price, case.clock, case.bidders, elapsed, min(horizon, case.clock))

    options = {"绝对报价":absolute_chance, "报价占箱价比例":relative_chance, "两种概率各半":blended_chance}
    five_seconds = [case for case in leads if case.clock >= 5 or
                    case.reply is not None and case.reply.delay is not None and case.reply.delay <= 5]
    return {"倒计时结束前":assess(leads, options, elapsed=0., horizon=float("inf"), baseline="绝对报价"),
            "五秒内":assess(five_seconds, options, elapsed=0., horizon=5., baseline="绝对报价")}


def evaluate_room(recordings: list[RecordedReplies], *, always_replies: bool) -> dict:
    from mumu_live_policy import reply_chance

    boundary = max(1, len(recordings)//4)
    train, test = recordings[:-boundary], recordings[-boundary:]
    train_cohorts, test_cohorts = reply_cohorts(train), reply_cohorts(test)
    result = {"训练盘面":len(train), "独立留出盘面":len(test), "同时核对的报价":{}}
    for name, cases in train_cohorts.items():
        if len(cases) < 8 or not test_cohorts[name]:
            continue
        modes = {"停手与耗时":"global", "加上报价与倒计时":"price_clock",
                 "再加已出价人数":"price_clock_bidders"}
        delayed = tuple(case.reply.delay for case in cases if case.reply is not None and case.reply.delay is not None)
        choices = {"只用已发生跟价的耗时":lambda case, elapsed, available: reply_chance(delayed, elapsed, available)}
        if always_replies:
            choices["现行大众场默认"] = lambda case, elapsed, available: 1.
        for label, mode in modes.items():
            profile = fit_profile(cases, mode)
            choices[label] = lambda case, elapsed, available, p=profile: p.chance(
                case.price, case.clock, case.bidders, elapsed, available)
        for label, mode in (("按倒计时结束校正","global"), ("按倒计时结束校正并加报价","price_clock")):
            profile = fit_profile(cases, mode, censor_deadline=True)
            choices[label] = lambda case, elapsed, available, p=profile: p.chance(
                case.price, case.clock, case.bidders, elapsed, available)
        result["同时核对的报价"][name] = {"较早报价数":len(cases), "较早停手数":len(cases)-len(delayed),
            "场景":{f"{wait}秒后预测随后{span}秒":assess(test_cohorts[name], choices, elapsed=wait, horizon=span)
                     for wait, span in ((0, 5), (2, 5), (0, 10))}}
    return result


def evaluate_history(recordings: list[RecordedReplies]) -> dict:
    cut = len(recordings)*3//4
    train, test = recordings[:cut], recordings[cut:]
    early, late = reply_cohorts(train), reply_cohorts(test)
    result = {"拟合录像":[row.identity for row in train], "留出录像":[row.identity for row in test],
              "同时核对的报价":{}}
    baseline = "报价、倒计时、出价人数"
    for name, training in early.items():
        if len(training) < 8:
            continue
        models = {baseline:fit_profile(training, "price_clock_bidders", censor_deadline=True),
                  "加入近期报价节奏和跳价":fit_profile(training, BIDDER_HISTORY_MODE, censor_deadline=True)}
        choices = {
            label:lambda case, elapsed, available, profile=profile: profile.chance(
                case.price, case.clock, case.bidders, elapsed, available, case.history)
            for label, profile in models.items()
        }
        scenarios, hazard_scenarios = {}, {}
        hazards = ReplyHazardProfile.fit_pair(training)
        hazard_baseline = "分时段跟价率"
        hazard_choices = ({hazard_baseline:hazards[0].chance, "分时段并计入报价节奏":hazards[1].chance}
                          if hazards else {})
        for elapsed, horizon in ((0, 3), (0, 5), (2, 3), (0, 10)):
            eligible = [case for case in late[name] if type(case.clock) is int and case.clock >= elapsed+horizon]
            if eligible:
                label = f"{elapsed}秒后预测随后{horizon}秒"
                scenarios[label] = assess(eligible, choices, elapsed=elapsed, horizon=horizon, baseline=baseline)
                if hazard_choices:
                    hazard_scenarios[label] = assess(
                        [case for case in eligible if case.history is not None], hazard_choices,
                        elapsed=elapsed, horizon=horizon, baseline=hazard_baseline)
        result["同时核对的报价"][name] = {"较早报价数":len(training), "场景":scenarios,
                                     "分时段模型":hazard_scenarios}
    return result


def evaluate_own_leads(recordings: list[RecordedReplies], ledger: dict, *, frozen_at: int, through: int) -> dict:
    """Compare response predictions using only games settled before each lead's match."""
    from mumu_generic_selfplay import paired_interval

    matches = []
    for recording in recordings:
        receipt = ledger.get(recording.identity, {})
        number = (receipt.get("goal_net") or {}).get("confirmed_rounds")
        own = [case for case in recording.cases if case.lead_seat == 0 and type(case.clock) is int and case.clock > 0]
        if type(number) is int and number <= through and own:
            matches.append((number, recording.identity, own))
    matches.sort()
    if len({number for number, _, _ in matches}) != len(matches):
        raise ValueError("复式跟价核对出现相同的实盘局号")
    past = [case for number, _, cases in matches if number <= frozen_at for case in cases]
    if len(past) < 40:
        raise ValueError("需要至少40次冻结前已核实的本人领先")
    mode = "price_clock_bidders"
    frozen = fit_profile(past, mode, censor_deadline=True)
    names = ("旧期冻结曲线", "持续更新曲线", "最近40笔与持续更新各半")
    compared = []
    for number, identity, cases in matches:
        if number <= frozen_at:
            continue
        rolling = fit_profile(past, mode, censor_deadline=True)
        recent = fit_profile(past[-40:], mode, censor_deadline=True)
        for case in cases:
            def predict(span):
                estimates = [profile.chance(case.price, case.clock, case.bidders, 0., span)
                             for profile in (frozen, rolling, recent)]
                forecasts = (estimates[0], estimates[1], fmean(estimates[1:]))
                return dict(zip(names, forecasts, strict=True))

            delay = case.reply.delay if case.reply is not None else None
            compared.append({"局次":number, "盘面":identity, "报价":case.price, "时钟":case.clock,
                             "已报价人数":case.bidders, "此前样本":len(past), "实际跟价秒":delay,
                             "五秒内":predict(5.) if case.clock >= 5 or delay is not None and delay <= 5 else None,
                             "终拍结束前":predict(case.clock)})
        past.extend(cases)

    def score(rows, window):
        inputs = [row for row in rows if row[window] is not None]
        if not inputs:
            return {"笔数":0}
        actual = [row["实际跟价秒"] is not None and (window != "五秒内" or row["实际跟价秒"] <= 5) for row in inputs]
        by_board = defaultdict(list)
        for index, row in enumerate(inputs):
            by_board[row["局次"]].append(index)
        baseline = [(row[window][names[0]] - observed)**2 for row, observed in zip(inputs, actual, strict=True)]
        results = {}
        for name in names:
            estimates = [row[window][name] for row in inputs]
            errors = [(probability-observed)**2 for probability, observed in zip(estimates, actual, strict=True)]
            deltas = [1000 * fmean(errors[i]-baseline[i] for i in indexes) for indexes in by_board.values()]
            results[name] = {"平均预测跟价率":round(fmean(estimates),5),
                             "盘面等权Brier":round(fmean(fmean(errors[i] for i in ix) for ix in by_board.values()),5),
                             "相对冻结版差95%区间":[round(x/1000,5) for x in paired_interval(deltas)] if len(deltas) > 1 else None}
        return {"笔数":len(inputs), "独立盘面":len(by_board), "实际跟价笔数":sum(actual), "结果":results}

    if not compared:
        raise ValueError("没有冻结后的本人领先录像可以核对")
    partitions = {"完整留出":compared, "较早40局":[r for r in compared if r["局次"] <= frozen_at+40],
                  "其余较晚盘面":[r for r in compared if r["局次"] > frozen_at+40]}
    return {"口径":"用结算后经核实的实盘局号锁定时间。固定本人领先画面可见的价格、时钟和参与人数，分别看五秒与倒计时结束前的跟价。"
                  "更新模型只能使用此前已经结算的局。五秒窗口若提前到期且未看到跟价，不计入五秒评分。",
            "冻结至实盘局":frozen_at, "截至实盘局":through,
            "结果":{label:{window:score(rows, window) for window in ("五秒内", "终拍结束前")}
                    for label, rows in partitions.items()}, "逐笔":compared}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--active", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--history-check", action="store_true", help="分离较晚录像，比较计入近期报价历史前后的概率误差")
    mode.add_argument("--own-leads", nargs=2, type=int, metavar=("冻结局", "截止局"),
                      help="按两个实盘局号复核新贵场本人出价后的跟价概率")
    args = parser.parse_args()
    from mumu_elite_rollout import EliteRollout
    from mumu_live_batch import AUTOPLAY_RECORDS

    active = args.active.resolve()
    elite = EliteRollout(active / "新贵场模型发布配置.json", active)
    if args.own_leads:
        from mumu_market_behavior import wallet_records

        frozen_at, through = args.own_leads
        if not 0 < frozen_at < through:
            parser.error("跟价校验的截止局须晚于冻结局")
        terms = json.loads(Path(elite.data["room_prices"]).read_text(encoding="utf-8"))
        recordings = room_replies(elite.folders, "新贵场", terms["final_opening"], terms["bid_step"])
        report = evaluate_own_leads(recordings, wallet_records(elite.folders), frozen_at=frozen_at, through=through)
        args.output.write_text(json.dumps({"场次":"新贵场", **report}, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        print(json.dumps(report["结果"], ensure_ascii=False))
        return
    rooms = {"大众场":room_replies((AUTOPLAY_RECORDS, active), "大众场", 80_000, 20_000, legacy=AUTOPLAY_RECORDS),
             "新贵场":room_replies(elite.folders, "新贵场", 250_000, 250_000)}
    if args.history_check:
        report = {room:evaluate_history(rows) for room, rows in rooms.items()}
    else:
        report = {room:evaluate_room(rows, always_replies=room == "大众场") for room, rows in rooms.items()}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    for room, result in report.items():
        counts = ((len(result["拟合录像"]), len(result["留出录像"])) if args.history_check
                  else (result["训练盘面"], result["独立留出盘面"]))
        print(room, *counts, flush=True)


if __name__ == "__main__":
    main()
