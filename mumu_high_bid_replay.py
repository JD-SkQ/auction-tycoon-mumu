"""Replay observed high quotes and stress-test a larger opponent bankroll."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from random import Random
from statistics import fmean

import torch

from mumu_auction_rl import DoubleQ, play_episode
from mumu_auction_sim import DEFAULT_OPENING, Policy, Scenario
from mumu_bid_windows import ExecutionWindows, MarketOffer
from mumu_final_advantage import load_networks, policy_factory
from mumu_generic_selfplay import FINAL, PASS, fixed_policy, match_context, match_number, paired_interval
from mumu_live_batch import read_journal, saved_summary
from mumu_market_replay import final_market, ranked_amounts


DEFAULT_WALLET = 600_000
RULE = "零支出规则"
STRESS_MODES = ("普通对手", "主动高价", "本席出价后才提高上限")


def high_bid_records(data: Path) -> list[dict]:
    rows = []
    for entry in read_journal(data/"batch.jsonl"):
        if entry["event"] != "完成一局":
            continue
        name = entry["folder"]
        summary = saved_summary(data/name)
        ranks = ranked_amounts(summary.get("last_visible_final_ranking", []))
        if ranks is None or max(ranks[seat] for seat in ("2P", "3P", "4P")) <= DEFAULT_WALLET:
            continue
        events = read_journal(data/name/"events.jsonl")
        rows.append({"match":name, "number":entry["count"], "ranks":ranks,
                     "events":events, "summary":summary, "settlement":entry.get("settlement")})
    return rows


def replay_record(row: dict) -> dict:
    events, summary, ranks, settlement = (row[key] for key in ("events", "summary", "ranks", "settlement"))
    market = final_market(events, summary)
    start = next(event["seconds"] for event in events if event["phase"] == "最终拍卖" and event.get("my_bid_panel"))
    tape = tuple(MarketOffer(round(event["seconds"]-start, 2), int(seat[0])-1, price)
                 for event in market["visible_offer_changes"] for seat,price in sorted(event["by_seat"].items(),key=lambda x:x[1]))
    opening = (market["opening_quote_seen_without_bidders"] or {}).get("price", DEFAULT_OPENING)
    leaders = tuple(ranks[f"{seat}P"] for seat in (2,3,4))
    winner = max(range(1,4),key=lambda seat:leaders[seat-1])
    highest = leaders[winner-1]
    price, cost = settlement["box_value"], settlement["winner_cost"]
    first = next((offer for offer in tape if offer.seat == 0),None)
    own_fees = next((bid["fees"] for bid in summary.get("model_bids", ()) if type(bid.get("fees")) is int),None)
    if own_fees is None and first is not None:
        own_fees = next((event["this_round_spent"] for event in reversed(events)
                         if event["phase"] == "最终拍卖" and event["seconds"] <= start+first.seconds
                         and type(event.get("this_round_spent")) is int),None)
    if (not market["last_rank_consistent_with_visible_offers_and_cost"] or first is None
            or first.price != ranks["1P"] or highest < ranks["1P"] or own_fees is None
            or any(max((offer.price for offer in tape if offer.seat == seat),default=0) != ranks[f"{seat+1}P"]
                   for seat in range(4))):
        return {"核验":"录像缺少一笔可锁定的本席报价或完整报价序列"}

    def run(keep_own, keep_tail, large_wallet):
        offers = tuple(offer for offer in tape if (keep_own or offer.seat != 0)
                       and (keep_tail or offer.seconds <= first.seconds or offer.price <= DEFAULT_WALLET))
        cash = (None, *(max(DEFAULT_WALLET, cap) if large_wallet else DEFAULT_WALLET for cap in leaders))
        caps = tuple(max((offer.price for offer in offers if offer.seat == seat), default=0) for seat in range(1,4))
        world = Scenario(price, 4, opening, (price,)*4, (own_fees,0,0,0), caps,(0,1,2,3),.25,
                         wallets=cash,market_offers=offers,recorded_rival_cost=(winner,highest,cost),
                         no_sale_penalty=0,entry_fee=0)
        rivals = (None, *(Policy(fixed_cap=cap) for cap in caps))
        timing = ExecutionWindows((1.,),(1.,),clocked_market=True)
        outcome = play_episode(world,DoubleQ(),rivals,Random(41),one_own_bid=True,execution=timing,
                               replay_first_bid=True,log=True)
        return {"本席收益":outcome.profit[0],"成交价":outcome.price,"赢家":outcome.leader+1 if outcome.leader is not None else None,
                "最终报价记录":outcome.bids}

    observed = run(True,True,True)
    return {"核验":"逐局结算一致" if observed["本席收益"] == settlement["my_delta"]
            and observed["成交价"] == highest else "逐局结算需复核",
            "实录":settlement,"可见排名":ranks,"照实录回放":observed,
            "60万资金限制":run(True,True,False),"等待且对手报价保持":run(False,True,True),
            "等待且不出现后来超过60万的报价":run(False,False,True)}


def high_opponent(cap: int, focus: int, reactive: bool):
    ordinary = fixed_policy(35_000,trade=True)

    def choose(view):
        if view.phase != 3 or (reactive and not any(e.seat == focus and e.phase == 3 and e.action >= FINAL
                                                   for e in view.public_actions)):
            return ordinary(view)
        return max((a for a,p in view.legal_prices.items() if a >= FINAL and p <= cap),default=PASS)

    return choose


def stress(make_match, profiles, cases, policies, repeat):
    report = {}
    for mode in STRESS_MODES:
        clustered = {name:defaultdict(list) for name in policies}
        totals = {name:[] for name in policies}
        for index, profile in enumerate(profiles):
            for replay in range(repeat):
                seed = 41100+index*57397+replay
                seat = replay % 4
                if mode == "普通对手":
                    rivals = [fixed_policy(20_000,trade=True),fixed_policy(40_000),fixed_policy(60_000)]
                    wallets = [DEFAULT_WALLET]*3
                else:
                    case = cases[(replay//4) % len(cases)]
                    arms = sorted((price for name,price in case["ranks"].items() if name!="1P"),reverse=True)[:2]
                    rivals = [high_opponent(cap,seat,mode == "本席出价后才提高上限") for cap in arms]
                    rivals.append(fixed_policy(40_000,trade=True))
                    wallets = [max(DEFAULT_WALLET,cap+50_000) for cap in arms]+[DEFAULT_WALLET]
                wallets.insert(seat,DEFAULT_WALLET)
                world = make_match(profile,seed,recorded=True,wallet=tuple(wallets))
                if world is None:
                    continue
                for name,make_policy in policies.items():
                    actor = make_policy(seed)

                    def first_bid_only(view):
                        if view.phase == 3 and any(e.phase == 3 and e.action >= FINAL for e in view.own_actions):
                            return PASS
                        return actor(view)

                    outcome = world.replay().run((*rivals[:seat],first_bid_only,*rivals[seat:]))
                    totals[name].append((outcome.profit[seat],outcome.final_price, outcome.leader == seat))
                    clustered[name][profile.id].append(outcome.profit[seat])
        report[mode] = {}
        for name, values in totals.items():
            differences = [fmean(mine-other for mine,other in zip(group,clustered[RULE][profile],strict=True))
                           for profile,group in clustered[name].items()]
            report[mode][name] = {"配对局数":len(values),"盘面数":len(differences),"平均净收益":round(fmean(v[0] for v in values),2),
                                 "相对零支出规则增量":round(fmean(differences),2),"增量95%区间":paired_interval(differences),
                                 "成交价超过60万次数":sum(v[1]>DEFAULT_WALLET for v in values)}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--audit",type=Path,required=True)
    parser.add_argument("--additional-audit",type=Path,required=True)
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--repeat",type=int,default=16)
    args = parser.parse_args()
    if args.repeat < 4:
        parser.error("每个盘面至少复核四次，以轮过全部席位")
    torch.set_num_threads(1)
    records = high_bid_records(args.data)
    if not records:
        raise ValueError("未找到录像中超过常规初始资金的对手报价")
    replay = {row["match"]:replay_record(row) for row in records}
    make,_,test,encoder = match_context(args.data,args.audit,args.additional_audit,synthetic_bounds=None)
    profiles = [profile for profile in test if match_number(profile) >= 148]
    if not profiles:
        raise ValueError("缺少第 148 局起可核对的留出盘面")
    networks = load_networks(args.model,encoder)
    policies = {RULE:lambda _:fixed_policy(40_000), "始终等待":lambda _: (lambda view:PASS),
                "双分支模型":policy_factory(encoder,networks,0,once=True,actions=(PASS,FINAL))}
    comparison = stress(make,profiles,records,policies,args.repeat)
    report = {"实际高价录像":replay,"四席财力压力对照":comparison,"常规初始资金":DEFAULT_WALLET,
              "说明":["按可见真实报价回放时，只在原赢家以原价拍中时使用实际结算费用",
                       "等待后对手继续或停止高价是两个假设。两段高价录像不用于拟合实际出现概率",
                       "压力对照用额外资金容纳两席高报价，模型只使用每席自己的可见信息",
                       "四席压力对照中的被测席位每局最多确认一笔报价"]}
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    for match,row in replay.items():
        print(match,row["核验"],{key:item["本席收益"] for key,item in row.items() if isinstance(item,dict) and "本席收益" in item},flush=True)
    for mode,rows in comparison.items():
        print(mode,{name:(row["平均净收益"],row["相对零支出规则增量"],row["成交价超过60万次数"])
                    for name,row in rows.items()},flush=True)


if __name__ == "__main__":
    main()
