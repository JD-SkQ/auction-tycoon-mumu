"""Pressure-test first offers on chronologically held out market recordings."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
import json
from pathlib import Path
from random import Random
from statistics import fmean

from mumu_auction_rl import BID_OFFSETS, DoubleQ, Observation, play_episode, shadow_quote
from mumu_auction_sim import SIMULATED_ENTRY_FEE, Policy, draw
from mumu_bid_limit import PriceLimit, fit_box_calibration
from mumu_follow_up_eval import match_number, prepare
from mumu_generic_selfplay import paired_interval
from mumu_live_batch import read_journal
from mumu_opponent_replies import HISTORY_MODES


BASELINE = "现行首笔"


@dataclass(frozen=True)
class FirstBid:
    original: DoubleQ
    offset: int | None = None
    reserve: int | None = None
    wait: bool = False

    def __getattr__(self, name):
        return getattr(self.original, name)

    def choose(self, observation, rng, epsilon):
        decision = self.original.choose(observation, rng, epsilon)
        if not isinstance(observation, Observation) or decision.action == 0:
            return decision
        if self.wait:
            return replace(decision, action=0)
        maximum = BID_OFFSETS[decision.action-1]
        if self.offset is not None:
            maximum = min(maximum, self.offset)
        if self.reserve is not None:
            remaining = observation.estimate-observation.fees-observation.minimum-self.reserve
            maximum = min(maximum, remaining)
        allowed = tuple(action for action in decision.legal if action == 0 or BID_OFFSETS[action-1] <= maximum)
        return replace(decision, action=max(allowed), legal=allowed)


def summarized(feats, baseline):
    outcomes = [episode for each in feats.values() for episode in each]
    paired = [fmean(a[0]-b[0] for a,b in zip(group,baseline[name],strict=True)) for name,group in feats.items()]
    risks = sum(net < 0 for net, *_ in outcomes)
    return {"录像数":len(feats),"模拟局数":len(outcomes),"平均净收益":round(fmean(v[0] for v in outcomes), 2),
            "相对现行增量":round(fmean(paired), 2),"增量95%区间":paired_interval(paired),
            "平均确认率":round(fmean(v[1] for v in outcomes), 4),"平均胜率":round(fmean(v[2] for v in outcomes), 4),
            "净亏率":round(risks/len(outcomes), 4),"报价窗口冲突":sum(v[3] for v in outcomes),
            "模拟对手追加报价":sum(v[4] for v in outcomes),
            "最低出价快捷键确认":sum(v[5] for v in outcomes),
            "快捷键高于原最低价的确认次数":sum(v[6] > 0 for v in outcomes),
            "快捷键最大额外报价":max(v[6] for v in outcomes),
            "逐局平均增量":{name:round(v,2) for name,v in zip(feats,paired,strict=True)}}


def evaluate(environment, wanted, repetitions, response, *, anchor_reference=False, candidate=None,
             respect_estimate_clock=False, compare_minimum_button=False, fit_bid_timing=False, calibration=None):
    prior, strategy, timing, _, _, held, _, calibrated = environment
    timing = replace(timing, reply_profile=calibrated if response else None, fit_bid_timing=fit_bid_timing)
    policies = {
        BASELINE:(strategy,timing),
        "建议出价时只报最低价":(FirstBid(strategy,offset=0),timing),
        "建议出价时最多加2万":(FirstBid(strategy,offset=20_000),timing),
        "报价预留4万":(FirstBid(strategy,reserve=40_000),timing),
        "报价预留6万":(FirstBid(strategy,reserve=60_000),timing),
        "剩5秒内才报最低价":(FirstBid(strategy,offset=0),replace(timing,first_offer_seconds=5)),
        "8秒内预填最低价且最后2秒确认":(FirstBid(strategy,offset=0),
                                     replace(timing,first_offer_seconds=8,first_offer_confirm_seconds=2)),
        "全程等待":(FirstBid(strategy,wait=True),timing),
    }
    if candidate is not None:
        policies["续训模型"] = candidate, timing
    if calibration is not None:
        policies["按原估值限制报价"] = PriceLimit(strategy, 0), timing
        policies["按校准总价限制报价"] = PriceLimit(strategy, 0, calibration), timing
        policies["按校准总价的下四分位限制报价"] = PriceLimit(strategy, 0, calibration, .25), timing
    if compare_minimum_button:
        minimum_rule = FirstBid(strategy, offset=0)
        for name, mode in (("锁定画面价","fixed"),("按提交时的最低价","floating")):
            policies[f"最低出价快捷键/{name}"] = minimum_rule, replace(timing,minimum_button=mode)
            policies[f"最后2秒用最低出价快捷键/{name}"] = minimum_rule, replace(
                timing,first_offer_seconds=2,minimum_button=mode)
    scores = {name:defaultdict(list) for name in policies}
    observations = {}
    for recording,(profile,quote,confirmed) in held.items():
        if (match_number(recording) not in wanted or not confirmed
                or (anchor_reference and sum(offer.seat == 0 for offer in profile.market_offers) > 1)):
            continue
        estimate_clock, estimate_time = quote.get("observed_timer"), quote.get("observed_at")
        if respect_estimate_clock and estimate_time is None:
            continue
        # Opponents can have high visible quotes; use the recorded seat limits rather than a shared wallet.
        opponents = (None, *(Policy(fixed_cap=cap) for cap in profile.rival_bids))
        scenario_model = replace(prior,samples=(profile,))
        observed = {"实盘有确认":bool(profile.own_final_bid),"实盘净收益":profile.my_delta,"实盘赢家总成本":profile.winner_cost,
                    "实盘估值":quote["estimate"], "盲盒结算总价":profile.value,
                    "首次记录估值的倒计时":estimate_clock, "首次记录估值距开场秒数":estimate_time,
                    "首个有效开价画面的倒计时":quote.get("opening_timer")}
        if calibration is not None:
            observed.update({"校准估值":round(calibration.price(quote["estimate"])),
                             "校准估值下四分位":round(calibration.price(quote["estimate"], .25))})
        plans = policies
        if respect_estimate_clock:
            plans = {k:(rule,replace(plan,first_observation_seconds=estimate_time,opening_timer=quote.get("opening_timer")))
                     for k,(rule,plan) in policies.items()}
        for i in range(repetitions):
            seed = match_number(recording)*65743+i
            world = draw(scenario_model,Random(seed),observed_box_value=True,
                         entry_fee=0 if anchor_reference else SIMULATED_ENTRY_FEE)
            roll = Random(seed^0x299A).random()
            world = replace(world,expected=(quote["estimate"],*world.expected[1:]),fees=(quote["fees"],*world.fees[1:]),
                            counteroffer_roll=roll/response if response and roll < response else None,
                            no_sale_penalty=0 if anchor_reference else world.no_sale_penalty)
            for name,(rule,execution) in plans.items():
                anchored = anchor_reference and name == BASELINE
                tape = replace(world,counteroffer_roll=None) if anchored else world
                result = play_episode(tape,rule,opponents,Random(seed^0xF90A),one_own_bid=True,execution=execution,
                                      replay_first_bid=anchored)
                scores[name][recording].append((result.profit[0],bool(result.own_confirmations),result.leader==0,
                                               result.execution_rejected,result.accepted_counteroffer,
                                               result.minimum_submissions,result.minimum_increase))
        run = scores[BASELINE][recording]
        observations[recording] = {**observed,"基线模拟确认率":round(fmean(row[1] for row in run),4),
                                   "基线模拟净收益":round(fmean(row[0] for row in run),2)}
    if not observations:
        return {"样本":0}
    confirmation_disagreement = sum(row["实盘有确认"] != (row["基线模拟确认率"] >= .5)
                                   for row in observations.values())
    settlement_disagreement = sum(row["实盘净收益"] != row["基线模拟净收益"] for row in observations.values())
    calculated = {name:summarized(rows,scores[BASELINE]) for name,rows in scores.items()}
    result = {"样本":len(observations),"原策略确认次数偏差的局数":confirmation_disagreement,
              "原策略净收益差异局数":settlement_disagreement,"以实际首笔为基线":anchor_reference,
              "方案":calculated,"实盘对照":observations}
    if calibration is not None:
        result["留出估值验证"] = {
            "原估值平均绝对误差": round(fmean(abs(row["实盘估值"]-row["盲盒结算总价"]) for row in observations.values()), 2),
            "校准平均绝对误差": round(fmean(abs(row["校准估值"]-row["盲盒结算总价"]) for row in observations.values()), 2),
            "实际盒值不低于下四分位比例": round(fmean(row["盲盒结算总价"] >= row["校准估值下四分位"]
                                                     for row in observations.values()), 4),
        }
    return result


def recorded_late_window(events, estimate, rule, timing):
    final = [row for row in events if row.get("phase") == "最终拍卖"]
    first_tap = next((row["seconds"] for row in final if row.get("action") == "已点出价按钮"),float("inf"))
    proposal = None
    for index,row in enumerate(final[1:],1):
        seconds, now = row.get("timer"), row["seconds"]
        if type(seconds) is not int or not 0 < seconds <= 8:
            continue
        if first_tap <= now:
            break
        panel = row.get("my_bid_panel") or {}
        if panel != final[index-1].get("my_bid_panel") or type(panel.get("amount")) is not int:
            continue
        quote = shadow_quote(row,estimate)
        if quote is None or quote.remaining != 5 or not rule.choose(quote,Random(7),0).action:
            continue
        change = quote.minimum-panel["amount"]
        if change < 0 or change % BID_OFFSETS[1]:
            continue
        increments = change//BID_OFFSETS[1]
        if not (panel.get("raise_enabled") if increments else panel.get("confirm_enabled")):
            continue
        needed = timing.prefill_time(increments,jump=bool(panel.get("jump_enabled")))
        proposal = {"开始":now,"开始帧":row.get("video_frame"),"当时倒计时":seconds,"最低价":quote.minimum,
                    "需要预填秒数":round(needed,2)}
        for later in final[index+1:]:
            time, timer = later["seconds"],later.get("timer")
            if time >= first_tap or timer == 0 or (later.get("my_bid_panel") or {}).get("highest") != panel["highest"]:
                break
            if type(timer) is int and 0 < timer <= 2 and time-now >= needed:
                return {**proposal,"状态":"录像覆盖预填及末秒窗口","覆盖到":time,"覆盖帧":later.get("video_frame")}
    if first_tap != float("inf"):
        return {**(proposal or {}),"状态":"原实盘操作占用可比窗口","原操作时间":first_tap}
    if proposal:
        return {**proposal,"状态":"后续画面未覆盖到确认窗口"}
    return {"状态":"录像中没有完整的末秒预填候选"}


def verify_late_windows(data, environment, wanted):
    _, strategy, timing, _, _, held, _, _ = environment
    rule = FirstBid(strategy,offset=0)
    rows = {}
    for recording,(_,quote,confirmed) in held.items():
        if confirmed and match_number(recording) in wanted:
            events = read_journal(data/recording.split("/",1)[1]/"events.jsonl")
            rows[recording] = recorded_late_window(events,quote["estimate"],rule,timing)
    return {"状态":dict(Counter(row["状态"] for row in rows.values())),"逐局":rows,
            "说明":"只核对实际可见的价格、倒计时及窗口，未模拟触控回执，也未推断当时会中标。"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--policy",type=Path,required=True)
    parser.add_argument("--candidate",type=Path,help="在同一批盘面和报价时钟上旁路比较续训模型")
    parser.add_argument("--cutoff",type=int,default=97,help="用于拟合对手和盘面统计的最后局号")
    parser.add_argument("--respect-estimate-clock",action="store_true",help="用录像时间锁定估值最早可用时点，并读取开场倒计时")
    parser.add_argument("--compare-minimum-button",action="store_true",help="离线比较最低出价锁价和按提交时最低价执行的结果")
    parser.add_argument("--fit-bid-timing",action="store_true",help="按实盘时间预算过滤来不及加价和确认的报价")
    parser.add_argument("--reply-history",choices=tuple(HISTORY_MODES),help="离线测试加价历史对对手跟价的影响")
    parser.add_argument("--calibrate-price-cap",action="store_true",help="从较早录像校准总价并比较按候选成交价限价")
    parser.add_argument("--last",type=int,required=True)
    parser.add_argument("--repetitions",type=int,default=36)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    if args.last < 150 or args.repetitions < 4 or not 1 <= args.cutoff < args.last:
        parser.error("需要第 150 局起的近期录像，每个录像至少回放四次")
    env = prepare(args.data,args.policy,args.cutoff,args.last,calibrated=True,
                  reply_mode=HISTORY_MODES[args.reply_history] if args.reply_history else "price_clock")
    candidate = DoubleQ.from_data(json.loads(args.candidate.read_text(encoding="utf-8"))) if args.candidate else None
    calibration = fit_box_calibration(args.data,args.cutoff) if args.calibrate_price_cap else None
    first_latest = max(150,args.cutoff+1)
    latest = set(range(first_latest,args.last+1))
    high = {match_number(name) for name,(profile,_,_) in env[5].items() if max(profile.rival_bids)>600_000}
    groups = {f"第{first_latest}局起":latest,"近期去除超过60万的报价":latest-high}
    first_early = max(120,args.cutoff+1)
    if candidate is None and first_early < 150:
        groups = {f"第{first_early}至149局":set(range(first_early,150)),**groups}
    report = {"拟合截至":args.cutoff,"最新录像":args.last,"每局回放次数":args.repetitions,
              "首笔":"基于首笔实录估值和可见报价重新决策","限制估值最早时点":args.respect_estimate_clock,
              "模拟最低出价快捷键":args.compare_minimum_button,
              "按照实盘预算过滤来不及的报价":args.fit_bid_timing,
              "跟价模型历史特征":args.reply_history,"高额报价局":sorted(high),"结果":{}}
    if args.candidate:
        report["续训模型"] = str(args.candidate.resolve())
    if calibration is not None:
        report["总价校准"] = {"样本数":len(calibration.residuals), "平均实盘估值":round(calibration.mean_estimate,2),
                            "平均实际盒值":round(calibration.mean_value,2), "估值校准斜率":round(calibration.slope,4)}
    for label,rounds in groups.items():
        results = {}
        report["结果"][label] = results
        for description,response,anchor in (("沿用可见报价",0.,False),("用校准模型模拟可能跟价",1.,False),
                                            ("用实录首笔作基线并模拟跟价",1.,True)):
            data = evaluate(env,rounds,args.repetitions,response,anchor_reference=anchor,candidate=candidate,
                            respect_estimate_clock=args.respect_estimate_clock,
                            compare_minimum_button=args.compare_minimum_button,
                            fit_bid_timing=args.fit_bid_timing,calibration=calibration)
            results[description] = data
            if data["样本"]:
                print(label,description,data["样本"],{name:row["相对现行增量"] for name,row in data["方案"].items()},flush=True)
    report["实录末秒窗口"] = verify_late_windows(args.data,env,latest)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
