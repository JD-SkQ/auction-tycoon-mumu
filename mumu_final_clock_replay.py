"""Measure how closely the terminal simulator can execute a recorded bid sequence."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random
from statistics import fmean
from types import SimpleNamespace

from mumu_auction_sim import FINAL_ATTEMPTS, ClueLot, ClueOffer
from mumu_bid_windows import FINAL_SECONDS, LATE_BID_SECONDS
from mumu_clue_sim import ClueRule, effect
from mumu_elite_match_review import save
from mumu_elite_rollout import EliteRollout
from mumu_generic_selfplay import Board, Decks, FINAL, Match, RoomRules, has_large_bid_jump
from mumu_market_behavior import market_schedule, wallet_records
from mumu_reply_windows import room_replies


MODES = tuple((tick, clock) for clock in ("计跟价等待", "跟价基准已吻合时按原时点", "按绝对时间")
              for tick in (.25, .125, .0625))


def quote_only_world(prices: dict) -> Match:
    # Every seat follows a specified price and time, so no private clues or wallet limits affect the test.
    clue = ClueRule.read(effect("随机显示1件藏品的轮廓。"))
    example = SimpleNamespace(id="clock", ordinary_price=3000, clue_offers=(ClueOffer(1, 1, 3000, clue),),
                              public_clues=((1, clue),), clue_lots=(ClueLot(1, 1, 1800, (), clue, panel_rule=clue),))
    rules = RoomRules(bid_step=prices["bid_step"], jump=prices["large_raise"],
                      attempts=prices.get("bid_attempts", FINAL_ATTEMPTS))
    return Match(Board((), ()), Decks([example]), SimpleNamespace(categories=()), 1., 0., prices["final_opening"],
                 100_000_000, seed=22, entry_fee=0, rules=rules)


def comparable_recordings(plan: EliteRollout, prices: dict, through: int):
    wallet = wallet_records(plan.folders)
    recordings = room_replies(plan.folders, prices["room"], prices["final_opening"], prices["bid_step"])
    eligible, excluded = [], Counter()
    for row in recordings:
        number = (wallet.get(row.identity, {}).get("goal_net") or {}).get("confirmed_rounds")
        if type(number) is not int or number > through:
            continue
        offers = row.trace.offers
        if (len({offer.seconds for offer in offers}) < len(offers)
                or any(old.seat == new.seat or old.price >= new.price for old, new in zip(offers, offers[1:]))):
            excluded["并帧或漏拍导致逐笔顺序未核实"] += 1
        elif max(Counter(offer.seat for offer in offers).values()) > prices.get("bid_attempts", FINAL_ATTEMPTS):
            excluded["可见报价次数超过桌规"] += 1
        elif row.trace.opening_timer < FINAL_SECONDS - 2:
            excluded["未记录到接近30秒的起始时钟"] += 1
        else:
            eligible.append((number, row))
    return sorted(eligible, key=lambda record: record[0]), dict(excluded)


def replay_number(world: Match, number: int, row) -> dict:
    trace = row.trace
    offers = trace.offers
    expected = [(offer.seat, offer.price) for offer in offers]
    offset = FINAL_SECONDS - trace.opening_timer
    orders = [tuple(Random(number * 1789 + index).sample(range(4), 4)) for index in range(4)]
    step, large = world.rules.bid_step, world.rules.jump
    actual_jump = any(case.lead_offset_steps is not None and case.lead_offset_steps * step >= large for case in row.cases)
    by_protocol = {}
    for tick, clock_mode in MODES:
        world.final_timing = (FINAL_SECONDS, LATE_BID_SECONDS, tick)
        aligned = clock_mode == "跟价基准已吻合时按原时点"
        policies = tuple(market_schedule(trace, seat, preserve_reply_delay=clock_mode != "按绝对时间", bid_step=step,
                                         seat_mapping=(0, 1, 2, 3) if aligned else None, rotation_slack=4 * tick)
                         for seat in range(4))
        results = []
        for order in orders:
            branch = world.replay()
            branch.final(4, order, policies)
            actual = [event for event in branch.all_actions if event.action >= FINAL]
            quoted = [(event.seat, event.price) for event in actual]
            elapsed = {key: event.final_seconds for key, event in zip(quoted, actual, strict=True)}
            delays = [elapsed[key] - offset - offer.seconds
                      for key, offer in zip(expected, offers, strict=True) if key in elapsed]
            simulated_jump = has_large_bid_jump(actual, world.opening, step, large)
            results.append({"同报价序列":quoted == expected, "中标人和末价相同":quoted[-1:] == expected[-1:],
                            "录到但未模拟的报价数":len(set(expected) - elapsed.keys()),
                            "可比报价的平均仿真迟延秒":round(fmean(delays), 3) if delays else None,
                            "实录大跳价":actual_jump, "模拟按金额有大跳价":simulated_jump,
                            "模拟按动作编号有大跳价":any(event.action == FINAL + 2 for event in actual)})
        by_protocol[f"{tick:g}秒轮转｜{clock_mode}"] = results
    return {"局号":number, "录像":row.identity, "真实报价数":len(expected), "我方有真实报价":bool(row.own_bid),
            "复现结果":by_protocol}


def summarize(sample):
    result = {}
    for label in sample[0]["复现结果"]:
        rows = [entry for table in sample for entry in table["复现结果"][label]]
        result[label] = {key:round(fmean(row[key] for row in rows if row[key] is not None), 5)
                         for key in rows[0]}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--active", type=Path, required=True)
    parser.add_argument("--through-round", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    active = args.active.resolve()
    plan = EliteRollout(active / "新贵场模型发布配置.json", active)
    prices = json.loads(Path(plan.data["room_prices"]).read_text(encoding="utf-8"))
    recordings, excluded = comparable_recordings(plan, prices, args.through_round)
    if len(recordings) < 16:
        parser.error("逐笔顺序可核对的已结算录像不足16局")
    cut = len(recordings) - min(60, len(recordings) // 3)
    world = quote_only_world(prices)
    rows = [replay_number(world, number, recording) for number, recording in recordings]
    report = {"口径":"固定录像里各席的报价与时点，检验模拟执行器能否还原。复现使用该局已经发生的动作，"
                    "不能用于预测改变动作后其他玩家的反应或净收益。",
              "独立录像":len(rows), "排除":excluded, "较早":summarize(rows[:cut]), "较晚":summarize(rows[cut:]),
              "较晚首局":rows[cut]["局号"], "逐盘":rows}
    save(args.output, report)
    print(json.dumps({key:value for key,value in report.items() if key != "逐盘"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
