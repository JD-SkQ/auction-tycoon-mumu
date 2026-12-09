"""Replay ordinary rival demand from earlier verified zero-spend tables."""

from __future__ import annotations

import argparse
from bisect import bisect_right
from dataclasses import dataclass, replace
from datetime import datetime
import json
from pathlib import Path
from random import Random
from statistics import fmean, median

from mumu_auction_sim import FINAL_ATTEMPTS, MatchSample, read_samples
from mumu_bid_windows import MarketOffer, MarketTrace, read_market_trace
from mumu_generic_selfplay import Event, FINAL, PASS, SEATS, bid_at_or_below
from mumu_public_live_trial import observed_actions


@dataclass(frozen=True)
class PassiveTable:
    sample: MatchSample
    completed_at: float
    trace: MarketTrace
    wallet_net: int
    spend_proof: str


def wallet_records(folders: list[Path]) -> dict:
    rows = {}
    for folder in folders:
        path = folder/"batch.jsonl"
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("event") == "完成一局" and row.get("folder"):
                rows[f"{folder.name}/{row['folder']}"] = row
    return rows


def zero_spend(summary: dict, events: list[dict], wallet_net: int) -> str | None:
    actions = observed_actions(summary)
    if actions["own_bid"] != 0 or actions["own_won"] is not False:
        return None
    if actions["clue_and_rush_spent"] is not None:
        return "支出回执" if actions["clue_and_rush_spent"] == 0 else None
    # Older traces predate expense receipts. Require several distinct final readings.
    last_reads = {}
    for event in reversed(events):
        if event.get("phase") != "最终拍卖" or type(event.get("this_round_spent")) is not int:
            continue
        if type(frame := event.get("video_frame")) is not int:
            continue
        last_reads.setdefault(frame, event["this_round_spent"])
        if len(last_reads) == 3:
            break
    if len(last_reads) == 3:
        return "三张终拍截图" if not any(last_reads.values()) else None
    settlement = summary.get("settlement") or {}
    box, cost = settlement.get("box_value"), settlement.get("winner_cost")
    if type(box) is int and type(cost) is int and cost > 0 and wallet_net == max(0, cost-box)//4:
        return "结算返还与钱包对账"
    return None


def verified_tables(folders: list[Path], samples: list[MatchSample], rows: dict, step: int) -> list[PassiveTable]:
    locations = {folder.name:folder for folder in folders}
    tables = []
    for sample in samples:
        row = rows.get(sample.id, {})
        wallet_net = row.get("observed_wallet_delta")
        if (sample.own_final_bid != 0 or sample.market_offers is None or sample.recorded_entry_fee != 0
                or row.get("net_source") != "结算页与大厅一致" or type(wallet_net) is not int):
            continue
        source, match = sample.id.split("/", 1)
        path = locations[source]/match
        try:
            summary = json.loads((path/"summary.json").read_text(encoding="utf-8"))
            events = [json.loads(line) for line in (path/"events.jsonl").read_text(encoding="utf-8").splitlines()]
        except (OSError, ValueError):
            continue
        if (proof := zero_spend(summary, events, wallet_net)) is None:
            continue
        trace = read_market_trace(events, sample.opening, step, include_own=True)
        if (trace is None or trace.opening_timer is None or trace.offers != sample.market_offers
                or any(offer.seat == 0 for offer in trace.offers)):
            continue
        if type(sample.winner_cost) is not int or sample.winner_cost < max(sample.rival_bids):
            continue
        tables.append(PassiveTable(sample, datetime.fromisoformat(row["time"]).timestamp(), trace, wallet_net, proof))
    return sorted(tables, key=lambda table:(table.completed_at, table.sample.id))


def market_schedule(trace: MarketTrace, seat: int, *, preserve_reply_delay: bool = False, bid_step: int | None = None,
                    seat_mapping: tuple[int, ...] | None = None, rotation_slack: float = 0.):
    """Translate a peer's previously observed quotes into timed reservation prices."""
    offset = max(0, 30-(trace.opening_timer or 30))
    offers = [offer for offer in trace.offers if offer.seat == seat]
    times = tuple(offer.seconds+offset for offer in offers)
    prices = tuple(offer.price for offer in offers)
    reply_anchors = {}
    last_lead = None
    for offer in trace.offers:
        if last_lead is not None and offer.price <= last_lead.price:
            continue
        if last_lead is not None and offer.seat != last_lead.seat:
            reply_anchors[offer.seat, offer.price] = last_lead, offer.seconds-last_lead.seconds
        last_lead = offer

    def choose(view):
        if view.timer_seconds is None or view.timer_seconds <= 0:
            return PASS
        previous = next((event for event in reversed(view.public_actions)
                         if event.action >= FINAL and event.final_seconds is not None), None)
        elapsed = (max(0., 30-view.timer_seconds) if previous is None
                   else previous.final_seconds+(view.seconds_since_offer or 0.))
        count = bisect_right(times, elapsed)
        if count == 0:
            return PASS
        maximum = prices[count-1]
        if (preserve_reply_delay and previous is not None and view.seconds_since_offer is not None
                and (reply := reply_anchors.get((seat, maximum)))):
            anchor, delay = reply
            # An unchanged recorded lead has already paid its reaction delay in the tape timestamp.
            # Tolerate only one simulated rotation of scheduling lag on that same lead.
            matches_tape = (seat_mapping is not None and previous.seat == seat_mapping[anchor.seat]
                            and previous.price == anchor.price
                            and previous.final_seconds <= offset + anchor.seconds + rotation_slack)
            if not matches_tape and view.seconds_since_offer < delay:
                return PASS
        return bid_at_or_below(view, maximum, bid_step=bid_step)

    return choose


def describe(outcomes: list[dict]) -> dict:
    wins = [row for row in outcomes if row["报价"]]
    positive = [row["返还"] for row in outcomes if row["返还"] > 0]
    net = sorted(row["被动净额"] for row in outcomes)
    gaps = [gap for row in outcomes for gap in row["跟价间隔"]]
    starts = [row["首报秒"] for row in wins]
    return {"局数":len(outcomes), "卖出比例":round(len(wins)/len(outcomes), 4),
            "成交末价均值":round(fmean(row["报价"] for row in wins)) if wins else None,
            "终盘参与人数均值":round(fmean(row["参与人数"] for row in outcomes), 3),
            "返还比例":round(len(positive)/len(outcomes), 4),
            "每局平均返还":round(sum(positive)/len(outcomes)),
            "返还中位数（有返还局）":round(median(positive)) if positive else 0,
            "零投入平均净额":round(fmean(net)),
            "去掉最大一局后净额均值":round(fmean(net[:-1])) if len(net)>1 else None,
            "首报时间中位秒":round(median(starts), 2) if starts else None,
            "跟价间隔中位秒":round(median(gaps), 2) if gaps else None,
            "五秒内跟价占全部跟价":round(fmean(gap <= 5 for gap in gaps), 4) if gaps else None}


def outcome(offers: tuple[MarketOffer, ...], net: int, *, entry_fee: int = 0) -> dict:
    leaders = []
    for offer in offers:
        if leaders and offer.price <= leaders[-1].price:
            continue
        if leaders and offer.seconds == leaders[-1].seconds:
            leaders[-1] = offer
        else:
            leaders.append(offer)
    return {"报价":leaders[-1].price if leaders else 0, "被动净额":net,
            "返还":max(0, net+entry_fee) if leaders else 0,
            "参与人数":len({offer.seat for offer in offers}),
            "首报秒":leaders[0].seconds if leaders else None,
            "跟价间隔":[after.seconds-before.seconds for before,after in zip(leaders,leaders[1:])
                        if before.seat != after.seat]}


def compare_simulation(make, test, training_samples, bank, held, info, coin_scale, *, repeat: int):
    from mumu_auction_planner_replay import opponents, rush_pattern
    from mumu_opponent_replies import market_cases

    step = info["最小加价"]
    patterns = [pattern for row in training_samples if (pattern := rush_pattern(row)) is not False]
    jumps = info["大额加价"]
    jump_rate = fmean(any(case.reply and case.reply.markup >= step+jumps
                          for case in market_cases(table.sample.id, table.trace.offers, step=step)) for table in bank)
    starts = [table.trace.offers[0].seconds for table in bank if table.trace.offers]
    delays = [case.reply.delay for table in bank for case in market_cases(table.sample.id, table.trace.offers, step=step)
              if case.reply is not None]
    ordinary = max((row.ordinary_price or 0 for row in training_samples), default=1600)
    results = []
    modes = (("规则机器人", .75, False), ("录像报价·原决策间隔", .75, False),
             ("录像报价·短决策间隔", .25, False), ("录像报价·保留跟价等待", .25, True))
    samples = {name:[] for name, _, _ in modes}
    for index, profile in enumerate(test):
        actual = held[profile.id]
        offset = max(0, 30-actual.trace.opening_timer)
        actual_bids = tuple(replace(offer, seconds=offer.seconds+offset) for offer in actual.trace.offers)
        real = outcome(actual_bids, actual.wallet_net)
        table = {"录像":profile.id, "实际":real, "模拟":{name:[] for name in samples}}
        for iteration in range(repeat):
            seed = 25721+index*52673+iteration
            focus = iteration % SEATS
            world = make(profile, seed, recorded=True)
            if world is None:
                continue
            model = Random(seed ^ 41609).choice(bank).trace
            for label, tick, hold_reply in modes:
                world.final_timing = (30., 5., tick)
                market = None if label == "规则机器人" else model
                rival, _ = opponents(seed, focus, patterns, ordinary, coin_scale, extreme_count=0, step=step,
                                     jump_rate=jump_rate, starts=starts, delays=delays, market_trace=market,
                                     preserve_market_reply=hold_reply)
                team = tuple((lambda view: PASS) if seat == focus else rival[seat] for seat in range(SEATS))
                sim = world.replay().run(team)
                offers = tuple(MarketOffer(event.final_seconds, event.seat, event.price) for event in sim.actions
                               if event.action >= FINAL and event.final_seconds is not None)
                row = outcome(offers, sim.profit[focus], entry_fee=world.entry_fee)
                table["模拟"][label].append(row)
                samples[label].append(row)
        if table["模拟"]["规则机器人"]:
            results.append(table)
    return {"留出桌数":len(results),
            "组别": {name:describe(rows) for name,rows in (("真人零投入",[row["实际"] for row in results]),*samples.items())},
            "逐桌": [{**row, "模拟":{name:describe(values) for name,values in row["模拟"].items()}} for row in results]}


def scheduled_responses(recording, offers, rules):
    """Forecast the first rival action from the visible prefix and older tape schedules."""
    from types import SimpleNamespace

    trace = recording.trace
    offset = max(0, 30-(trace.opening_timer or 30))
    attempts = [0]*SEATS
    windows = {}
    for lead in trace.offers:
        attempts[lead.seat] += 1
        if lead.seat != 0:
            continue
        eligible = tuple(seat for seat in range(1, SEATS) if attempts[seat] < rules.get("bid_attempts", FINAL_ATTEMPTS))
        price = lead.price + rules["bid_step"]
        legal = {PASS:0, FINAL:price, FINAL+1:price+rules["bid_step"], FINAL+2:price+rules["large_raise"]}
        event = Event(4, 3, 0, FINAL, lead.price, lead.seconds+offset)
        windows[lead.price] = event, eligible, legal
    result = {}
    for case in recording.cases:
        if case.lead_seat != 0 or type(case.clock) is not int or case.clock < 5:
            continue
        event, eligible, legal = windows[case.price]
        views = tuple(SimpleNamespace(timer_seconds=case.clock-elapsed, public_actions=(event,),
                                      seconds_since_offer=elapsed, legal_prices=legal)
                      for elapsed in (tick*.25 for tick in range(1, 21)) if elapsed < case.clock)
        result[case.price] = fmean(any(peers[seat-1](view) != PASS for view in views for seat in eligible)
                                   for peers in offers)
    return result


def compare_active_replies(early, late, tapes, rules, *, tape_label="零投入录像驱动的三席") -> dict:
    from mumu_reply_windows import ReplyHazardProfile, assess, fit_profile

    prior_cases = [case for table in early for case in table.cases if case.lead_seat == 0]
    future_cases = [case for table in late for case in table.cases
                    if case.lead_seat == 0 and type(case.clock) is int and case.clock >= 5]
    if len(prior_cases) < 8 or not future_cases or len(tapes) < 8:
        raise ValueError("较早和较晚录像中的可核验本人报价或对手模板不足")
    peers = [tuple(market_schedule(tape, seat, preserve_reply_delay=True) for seat in range(1, SEATS))
             for tape in tapes]
    scheduled = {table.identity:scheduled_responses(table, peers, rules) for table in late}
    clock_model = fit_profile(prior_cases, "price_clock_bidders", censor_deadline=True)
    hazards = ReplyHazardProfile.fit_pair(prior_cases)
    baseline = "真实报价与倒计时基线"
    choices = {baseline:lambda case, elapsed, horizon: clock_model.chance(
                   case.price, case.clock, case.bidders, elapsed, horizon),
               tape_label:lambda case, elapsed, horizon: scheduled[case.recording][case.price]}
    if hazards:
        choices["真人跟价时间与报价节奏"] = hazards[1].chance
    return {"较早已报价桌数":sum(bool(row.own_bid) for row in early), "较早对手录像模板数":len(tapes),
            "较晚已报价桌数":sum(bool(row.own_bid) for row in late),
            "留出录像":[table.identity for table in late if table.own_bid],
            "口径":"保留我方已实际提交的价格与同一画面的完整排名作为起点，只预测随后五秒是否出现对手跟价。",
            "五秒留出核对": assess(future_cases, choices, elapsed=0, horizon=5, baseline=baseline)}


def evaluate_active_replies(folders, samples, journal, rules) -> dict:
    from mumu_reply_windows import room_replies

    def actual_time(tape):
        return datetime.fromisoformat(journal[tape.identity]["time"]).timestamp()

    opening, step = rules["final_opening"], rules["bid_step"]
    recordings = room_replies(tuple(folders), rules["room"], opening, step, legacy=folders[0])
    active = sorted((table for table in recordings if table.own_bid and table.identity in journal),
                    key=lambda row:(actual_time(row), row.identity))
    passive = verified_tables(folders, samples, journal, step)
    if len(passive) < 10:
        raise ValueError("较早的零投入模板不足")
    # Keep both predictor families on recordings collected before the same boundary.
    cut = max(len(active)*3//4, bisect_right([actual_time(table) for table in active], passive[9].completed_at))
    early, late = active[:cut], active[cut:]
    if len(early) < 12 or len(late) < 6:
        raise ValueError("完整记录我方报价的桌数不足")
    sealed = actual_time(late[0])
    passive = [table for table in passive if table.completed_at < sealed]
    report = compare_active_replies(early, late, [table.trace for table in passive], rules)
    report["较早零投入模板数"] = report.pop("较早对手录像模板数")
    return report


def main():
    from mumu_generic_selfplay import recorded_room_context

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, action="append", required=True)
    parser.add_argument("--room-prices", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=12)
    parser.add_argument("--active-reply-check", action="store_true", help="用较晚的主动报价录像核对五秒跟价")
    parser.add_argument("--reply-training", type=Path, help="指定已冻结的跟价训练录像")
    parser.add_argument("--reply-validation", type=Path, help="指定时间上较晚且完全独立的验收录像")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("复跑次数至少一次")
    folders = list(dict.fromkeys(path.resolve() for path in args.data))
    rules = json.loads(args.room_prices.read_text(encoding="utf-8"))
    if args.reply_training or args.reply_validation:
        if not (args.active_reply_check and args.reply_training and args.reply_validation):
            parser.error("须同时指定主动报价复核、训练与独立验收录像")
        from mumu_auction_planner_replay import recorded_peer_markets
        from mumu_reply_windows import room_replies

        train_ids = set(json.loads(args.reply_training.read_text(encoding="utf-8")))
        test_ids = set(json.loads(args.reply_validation.read_text(encoding="utf-8")))
        if not train_ids or not test_ids or train_ids & test_ids:
            parser.error("训练和验收录像必须互不重叠")
        room, opening, step = (rules[key] for key in ("room", "final_opening", "bid_step"))
        recordings = room_replies(tuple(folders), room, opening, step)
        early = [row for row in recordings if row.identity in train_ids]
        late = [row for row in recordings if row.identity in test_ids]
        if not early or not late or early[-1].timestamp >= late[0].timestamp:
            parser.error("较早训练录像必须全部完成于最早的验收录像之前")
        samples = read_samples(folders, room=room, bid_step=step, default_opening=opening,
                               max_clue_increment=None, final_attempts=rules.get("bid_attempts", FINAL_ATTEMPTS))
        bank = recorded_peer_markets(folders, [row for row in samples if row.id in train_ids], opening, step)
        report = compare_active_replies(early, late, [tape for _, tape in bank], rules,
                                        tape_label="本人不报价的录像驱动三席")
        report["对手模板来源"] = [identity for identity, _ in bank]
        report["已有报价的早期训练录像"] = [table.identity for table in early if table.own_bid]
        report["模板口径"] = "只用较早且本人未参与终拍的对手报价轨迹，线索投入按各局实录。"
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        print(json.dumps(report["五秒留出核对"], ensure_ascii=False), flush=True)
        return
    if rules["room"] != "大众场":
        parser.error("本轮只验收有足够实录零投入桌的大众场")
    rows = wallet_records(folders)
    all_samples = read_samples(folders, max_clue_increment=None)
    if args.active_reply_check:
        report = evaluate_active_replies(folders, all_samples, rows, rules)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        print(json.dumps(report["五秒留出核对"], ensure_ascii=False), flush=True)
        return
    tables = verified_tables(folders, all_samples, rows, rules["bid_step"])
    boundary = len(tables)*3//4
    if boundary < 16 or len(tables)-boundary < 6:
        parser.error("可核验零投入录像不足")
    bank = tables[:boundary]
    held = {table.sample.id:table for table in tables[boundary:]}
    training = {identity for identity,row in rows.items()
                if datetime.fromisoformat(row["time"]).timestamp() <= bank[-1].completed_at}
    make, train, test, encoder, info = recorded_room_context(folders,args.room_prices,args.audit,
                            read_card_stars=True,empirical_mean=True,training_ids=training,validation_ids=set(held))
    print("录像报价拟合",len(bank),"较晚盘面",len(test),flush=True)
    report = compare_simulation(make, test, train, bank, held, info, encoder.coin_scale, repeat=args.repeat)
    report["拟合用零投入录像"] = [table.sample.id for table in bank]
    report["较晚零投入的证据"] = {identity:table.spend_proof for identity,table in held.items()}
    report["验收口径"] = ("只用较早的真实零投入桌抽取三席报价时间与金额。把报价转换成机器人合法动作，用较晚的独立盘面验收。"
                         "模拟净额保留3750入场费和100000流拍扣款。返还单列，对手的线索费用按模拟流程产生。")
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report["组别"],ensure_ascii=False),flush=True)


if __name__ == "__main__":
    main()
