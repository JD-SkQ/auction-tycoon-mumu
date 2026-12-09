"""Evaluate minimum late rebids against one confirmed bid on recorded markets."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path
from random import Random
from statistics import fmean

from mumu_auction_rl import DoubleQ, play_episode
from mumu_auction_sim import SIMULATED_ENTRY_FEE, STEP, Policy, draw, fit, read_samples
from mumu_bid_windows import ExecutionWindows, counteroffer_bands, read_market_trace, recorded_windows
from mumu_box_value import match_order
from mumu_opponent_replies import ReplyProfile, market_cases


def match_number(recording):
    return match_order(recording.split("/", 1)[1])[0]


def prepare(data, model_file, cutoff, last, calibrated=False, *, reply_mode="price_clock"):
    samples = [s for s in read_samples([data]) if s.market_offers is not None and match_number(s.id) <= last]
    training = [s for s in samples if match_number(s.id) <= cutoff]
    policy = DoubleQ.from_data(json.loads(model_file.read_text(encoding="utf-8")))
    if not policy.clocked:
        raise ValueError("需要使用倒计时的出价模型")
    timing = replace(ExecutionWindows.from_windows(recorded_windows(data), {s.id for s in training}),
                     clocked_market=True)
    histories = [s.market_offers for s in training if s.own_final_bid == 0]
    early_replies = counteroffer_bands(histories)
    late_replies = counteroffer_bands(histories, late_only=True)
    reply_profile = (ReplyProfile([case for sample in training if sample.own_final_bid == 0
                                  for case in market_cases(sample.id, sample.market_offers, step=STEP)],
                                  mode=reply_mode) if calibrated else None)
    held = {}
    missing = Counter()
    for sample in samples:
        if match_number(sample.id) <= cutoff:
            continue
        clip = data / sample.id.split("/", 1)[1]
        summary = json.loads((clip / "summary.json").read_text(encoding="utf-8"))
        notes = summary.get("model_bids", ())
        quote = next((note for note in notes if type(note.get("estimate")) is int and type(note.get("fees")) is int), None)
        if quote is None:
            missing["未抓到实盘估值与费用"] += 1
            continue
        receipt = next((note for note in notes if note.get("status") == "出价回执已确认"
                        and note.get("bid_number", 1) == 1), None)
        events = [json.loads(line) for line in (clip / "events.jsonl").read_text(encoding="utf-8").splitlines()]
        first_estimate = next((event for event in events if event.get("phase") == "最终拍卖"
                               and (note := event.get("model_bid") or {}).get("estimate") == quote["estimate"]
                               and note.get("fees") == quote["fees"]), None)
        trace = read_market_trace(events, sample.opening, STEP, include_own=True)
        if first_estimate is not None:
            quote = {**quote, "observed_timer":first_estimate.get("timer")}
            if trace is not None and type(first_estimate.get("seconds")) in (int, float):
                quote.update(observed_at=round(max(0, first_estimate["seconds"]-trace.started_at), 2),
                             opening_timer=trace.opening_timer)
        tape = trace.offers if trace is not None else None
        captured = next((offer for offer in tape or () if offer.seat == 0), None)
        confirmed = (receipt is None and captured is None and not sample.own_final_bid) or (
            receipt is not None and captured is not None and captured.price == receipt["target"])
        if tape is not None and tuple(offer for offer in tape if offer.seat != 0) == sample.market_offers:
            sample = replace(sample, market_offers=tape)
        else:
            confirmed = False
        held[sample.id] = sample, quote, confirmed
    return fit(training), policy, timing, early_replies, late_replies, held, missing, reply_profile


environment = None


def start_worker(*args):
    global environment
    environment = prepare(*args)


def evaluate(task):
    match_numbers, anchor, stress, repetitions, reserves = task
    prior, policy, timing, early, late, held, _missing, reply_profile = environment
    if stress:
        timing = (replace(timing, reply_profile=reply_profile) if reply_profile is not None
                  else replace(timing, counteroffers=early, late_counteroffers=late))
    settings = [(reserve, 2) for reserve in reserves] + [(60_000, 1), (60_000, 3)]
    choices = {"单笔": timing}
    for reserve, confirm in settings:
        choices[f"{reserve}/{confirm}"] = replace(timing, own_confirm_limit=2, follow_up_reserve=reserve,
                                                  follow_up_seconds=5, follow_up_minimum_only=True,
                                                  follow_up_confirm_seconds=confirm)
    groups = {name: defaultdict(list) for name in choices}
    first_misses = set()
    accepted_reactions = Counter()
    for recording, (profile, quote, confirmed) in held.items():
        if match_number(recording) not in match_numbers or (anchor and not confirmed):
            continue
        model = replace(prior, samples=(profile,))
        for repeat in range(repetitions):
            seed = match_number(recording)*65743+repeat
            world = draw(model, Random(seed), observed_box_value=True, entry_fee=0 if anchor else SIMULATED_ENTRY_FEE)
            response = Random(seed ^ 0x8FA3).random()
            world = replace(world, expected=(quote["estimate"], *world.expected[1:]),
                            fees=(quote["fees"], *world.fees[1:]),
                            no_sale_penalty=0 if anchor else world.no_sale_penalty,
                            counteroffer_roll=response/stress if stress and response < stress else None)
            opponents = (None, *(Policy(fixed_cap=cap) for cap in profile.rival_bids))
            for name, execution in choices.items():
                result = play_episode(world, policy, opponents, Random(seed ^ 0xF90A), one_own_bid=True,
                                      execution=execution, replay_first_bid=anchor)
                groups[name][recording].append((result.profit[0], result.own_confirmations,
                                                result.leader == 0, result.execution_rejected))
                if result.accepted_counteroffer:
                    accepted_reactions[name] += 1
                if name == "单笔" and anchor and bool(result.own_confirmations) != bool(profile.own_final_bid):
                    first_misses.add(recording)
    if not groups["单笔"]:
        return {"样本":0,"方案":{}, "模拟进程":os.getpid()}
    return {"样本": len(groups["单笔"]), "每局重放": repetitions, "锁定真实首笔": anchor,
            "受跟价压力的模拟比例": stress, "首笔与录像不一致": sorted(first_misses),
            "方案": {name: compare(rows, groups["单笔"], accepted_reactions[name]) for name, rows in groups.items()},
            "模拟进程": os.getpid()}


def compare(rows, baseline, reactions):
    net = [net for group in rows.values() for net, *_ in group]
    wins = sum(win for group in rows.values() for _, _, win, _ in group)
    extras = sum(n > 1 for group in rows.values() for _,n,_,_ in group)
    failures = sum(failed for group in rows.values() for *_,failed in group)
    by_match = {name: fmean(a[0]-b[0] for a,b in zip(group,baseline[name],strict=True))
                for name,group in rows.items()}
    values = tuple(by_match.values())
    rng = Random(49320)
    resampled = sorted(fmean(rng.choices(values, k=len(values))) for _ in range(3000))
    return {"每局净收益":round(fmean(net)), "收益增量":round(fmean(values)),
            "按录像重采样95%区间":[round(resampled[75]),round(resampled[2924])],
            "净亏率":round(sum(n<0 for n in net)/len(net),4), "胜率":round(wins/len(net),4),
            "第二笔确认次数":extras,"报价窗口冲突次数":failures,"接受对手反应次数":reactions,
            "逐录像增量":{name:round(value) for name,value in by_match.items()}}


def completed_second_bid_trials(path: Path) -> set[int]:
    active = None
    rounds = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue  # The live worker might still be appending its latest row.
        if row["event"] == "开始后续报价试测":
            active = row
        elif row["event"] == "结束后续报价试测" and active and row.get("run_id") == active.get("run_id"):
            active = None
        elif row["event"] == "完成一局" and active:
            limit = active.get("until_completed_rounds")
            if limit is None or row["count"] <= limit:
                rounds.add(row["count"])
    return rounds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--last", type=int, default=134)
    parser.add_argument("--workers", type=int, default=min(16,os.cpu_count() or 1))
    parser.add_argument("--repetitions", type=int, default=48)
    parser.add_argument("--calibrated-replies", action="store_true", help="用记录中的价格和倒计时估计跟价率")
    args = parser.parse_args()
    cutoff = 97
    parameters = args.data,args.policy,cutoff,args.last,args.calibrated_replies
    _, _, timing, early, late, _, missing, reply_profile = prepare(*parameters)
    newest = set(range(120, args.last+1))
    ranges = {"较早留出":set(range(98,min(args.last,119)+1)),"最新留出":newest}
    journal = args.data/"batch.jsonl"
    if journal.is_file():
        trial = completed_second_bid_trials(journal)
        ranges.update({"最新留出中的试测":newest & trial,"最新留出中的单次出价":newest - trial})
    specs = [(label, (numbers,anchor,stress,args.repetitions,(40_000,60_000,75_000,90_000)))
             for label,numbers in ranges.items() if numbers
             for anchor in (True,False) for stress in (0.,.25,1.)
             if label in ("较早留出","最新留出") or anchor]
    print(f"CPU 回放 {len(specs)} 组，拟合截至第 {cutoff} 局，验证截至第 {args.last} 局",flush=True)
    with ProcessPoolExecutor(max_workers=args.workers,initializer=start_worker,initargs=parameters) as workers:
        computed = list(workers.map(evaluate, (args for _,args in specs)))
    results = {}
    for (label,(_,anchor,stress,*_rest)),audit in zip(specs,computed,strict=True):
        mode = "实录首笔" if anchor else "模型首笔"
        results.setdefault(label,{})[f"{mode}/跟价{int(stress*100)}%"] = audit
        if audit["方案"]:
            primary = audit["方案"]["60000/2"]
            print(label,mode,stress,audit["样本"],primary["收益增量"],primary["按录像重采样95%区间"],flush=True)
    summary = {"拟合截至":cutoff,"验证截至":args.last,
               "跟价模型":"按价格与倒计时校准" if reply_profile is not None else "原价格分档压力模型",
               "各组对局编号":{name:sorted(numbers) for name,numbers in ranges.items()},
               "各价位档跟价样本量":[len(group) for group in early],
               "各价位档末秒跟价样本量":[len(group) for group in late],
               "报价执行时间":timing.report(),"剔除原因":dict(missing),
               "模拟进程":[os.getpid(),*sorted({r["模拟进程"] for r in computed})],
               "结果":results}
    args.output.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
