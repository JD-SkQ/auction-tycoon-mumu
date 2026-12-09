"""Compare the simulator's settlement arithmetic to completed game records."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import fmean

from mumu_auction_sim import Scenario, settlement_profit
from mumu_box_value import complete_settlement
from mumu_live_batch import AUTOPLAY_RECORDS, read_journal
from mumu_market_replay import ranked_amounts


def final_fees(events):
    readings = {}
    for row in events:
        if (row.get("phase") != "最终拍卖" or row.get("model_bid") or row.get("model_clue")
                or type(timer := row.get("timer")) is not int or timer <= 0):
            continue
        spent = row.get("this_round_spent")
        wallet = row.get("wallet")
        if type(spent) is int and spent >= 0 and type(wallet) is int and wallet >= 0:
            frame = row.get("video_frame")
            identity = ("frame", frame) if type(frame) is int else ("seconds", row["seconds"])
            readings[identity] = spent, wallet
    sequence = list(readings.values())
    if len(sequence) >= 2 and sequence[-1] == sequence[-2]:
        return sequence[-1]
    return None


def inspect(path: Path, room: str, default_entry: int, *, legacy_room: str | None):
    raw = json.loads(path.read_text(encoding="utf-8"))
    result = raw.get("settlement") or {}
    if raw.get("room", legacy_room) != room or not complete_settlement(result):
        return None
    if type(result.get("own_won")) is not bool or type(result.get("my_delta")) is not int:
        return None
    if result.get("outcome") == "无人问津":
        return None
    ranks = ranked_amounts(raw.get("last_visible_final_ranking", ()))
    if ranks is None or list(ranks.values()).count(max(ranks.values())) != 1:
        return None
    if (fees := final_fees(read_journal(path.with_name("events.jsonl")))) is None:
        return None
    spent, wallet = fees
    lobby = raw.get("lobby_bankroll_start") or {}
    after = raw.get("lobby_bankroll_return") or {}
    observed_entry = lobby.get("shown_entry_fee")
    entry = observed_entry if type(observed_entry) is int and observed_entry >= 0 else default_entry
    winner = int(max(ranks, key=ranks.get)[0])-1
    if (winner == 0) != result["own_won"]:
        return None
    price = ranks[f"{winner+1}P"]
    all_in = result["winner_cost"]
    if all_in < price+entry:
        return None
    bill = None if winner == 0 else (winner, price, all_in-entry)
    world = Scenario(result["box_value"], 4, 0, (), (spent, 0, 0, 0), (), (0, 1, 2, 3), .25,
                     recorded_rival_cost=bill, entry_fee=entry)
    expected = settlement_profit(world, winner, price)[0]
    before_entry = lobby.get("wallet")
    end_wallet = after.get("wallet")
    return {"对局":f"{path.parent.parent.name}/{path.parent.name}", "本席中标":winner == 0, "进场费":entry,
            "大厅实读进场费":observed_entry, "本席线索与抢拍费":spent, "最高竞拍报价":price,
            "盒值":result["box_value"], "赢家总花费":all_in, "赢家非报价费用":all_in-price,
            "本席结算":result["my_delta"], "模拟本席结算":expected,
            "模拟与结算差值":expected-result["my_delta"],
            "可见余额扣费差值":wallet-(before_entry-entry-spent) if type(before_entry) is int else None,
            "大厅余额与结算差值":end_wallet-before_entry-result["my_delta"]
            if type(end_wallet) is int and type(before_entry) is int else None}


def run(folders, room, fee, *, legacy=None):
    rows = []
    for folder in folders:
        for path in folder.glob("第*局-第*次/summary.json"):
            try:
                row = inspect(path, room, fee, legacy_room=room if folder == legacy else None)
            except (OSError, ValueError, KeyError):
                continue
            if row:
                rows.append(row)
    return {"核对局数":len(rows), "赢家与结算差值":dict(Counter(row["模拟与结算差值"] for row in rows if row["本席中标"])),
            "未中标者与结算差值":dict(Counter(row["模拟与结算差值"] for row in rows if not row["本席中标"])),
            "可见余额扣费差值":dict(Counter(row["可见余额扣费差值"] for row in rows if row["可见余额扣费差值"] is not None)),
            "大厅余额与结算差值":dict(Counter(row["大厅余额与结算差值"] for row in rows if row["大厅余额与结算差值"] is not None)),
            "逐局":rows}


def public_zero_spend(folders):
    rows = []
    for folder in folders:
        for event in read_journal(folder/"batch.jsonl"):
            if (event.get("event") != "完成一局" or event.get("room", "大众场") != "大众场"
                    or event.get("net_source") != "结算页与大厅一致"):
                continue
            net = event.get("observed_wallet_delta")
            if type(net) is not int:
                continue
            path = folder/event["folder"]/"summary.json"
            if not path.is_file():
                continue
            summary = json.loads(path.read_text(encoding="utf-8"))
            ranks = ranked_amounts(summary.get("last_visible_final_ranking", ()))
            if ranks is None or ranks["1P"] != 0 or summary.get("first_visible_own_bid"):
                continue
            lobby = summary.get("lobby_bankroll_start") or {}
            if lobby.get("shown_entry_fee") != 0:
                continue
            receipt = summary.get("clue_cost_receipt") or {}
            if receipt.get("displayed_total") != 0 or receipt.get("unexplained") != 0:
                fees = final_fees(read_journal(path.with_name("events.jsonl")))
                if fees is None or fees[0] != 0:
                    continue
            if summary.get("settlement", {}).get("own_won") or net != event["settlement"].get("my_delta"):
                continue
            rows.append({"对局":f"{folder.name}/{event['folder']}", "钱包净收益":net,
                         "全员流拍":event["settlement"].get("outcome") == "无人问津"})
    values = [row["钱包净收益"] for row in rows]
    return {"核对局数":len(rows), "正收益局":sum(value > 0 for value in values),
            "零收益局":sum(value == 0 for value in values), "负收益局":sum(value < 0 for value in values),
            "每局平均":round(fmean(values)) if values else None,
            "最大单局亏损":max(0, -min(values)) if values else None, "核对到的全员流拍":sum(row["全员流拍"] for row in rows),
            "核对口径":"大厅进场费为零，终拍投入为零，本席未报价，钱包变化与结算页一致。", "逐局":rows}


def main():
    from mumu_elite_rollout import EliteRollout

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--active", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    active = args.active.resolve()
    elite = EliteRollout(active/"新贵场模型发布配置.json", active)
    public_folders = (AUTOPLAY_RECORDS, active)
    report = {"大众场":run(public_folders,"大众场",0,legacy=AUTOPLAY_RECORDS),
              "新贵场":run(elite.folders,"新贵场",elite.entry_fee),
              "大众场零投入":public_zero_spend(public_folders)}
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    for room, counts in report.items():
        print(room, {key:value for key,value in counts.items() if key != "逐局"}, flush=True)


if __name__ == "__main__":
    main()
