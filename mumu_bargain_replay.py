"""Compare fixed minimum bids against recorded final auction clocks."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import fmean

from mumu_auction import BidPanel
from mumu_bid_windows import read_market_trace
from mumu_live_policy import BargainRoundPolicy


def first_quote(events: list[dict], cap: int, window: int, *, rules: dict | None = None) -> dict | None:
    policy = BargainRoundPolicy(cap, window_seconds=window, **(rules or {}))
    amount = None
    for event in events:
        if event.get("phase") != "最终拍卖" or not event.get("my_bid_panel"):
            continue
        panel = dict(event["my_bid_panel"])
        if amount is not None and panel.get("highest") is not None:
            ready = amount > panel["highest"]
            panel.update(amount=amount, confirm_enabled=ready, confirm_label="确认出价" if ready else "请提高出价")
        data = {**event, "my_bid_panel":panel}
        data.setdefault("bid_increments", {"small":policy.step, "large":policy.jump})
        button, _ = policy.decision(data, event["seconds"])
        if button is None:
            continue
        policy.applied(BidPanel(**panel), button, event["seconds"])
        if button == "确认出价":
            return {"amount":panel["amount"], "seconds":event["seconds"], "timer":event["timer"],
                    "fees":event["this_round_spent"]}
        amount = panel["amount"]+int(button.replace(",", ""))
    return None


def replay(folders: list[Path], caps: list[int], windows: list[int], *, prices: dict | None = None) -> dict:
    rules = {"opening":prices["final_opening"], "step":prices["bid_step"], "jump":prices["large_raise"],
             "attempts":prices.get("bid_attempts", 5)} if prices else None
    room = prices["room"] if prices else "新贵场"
    opening, step = (rules["opening"],rules["step"]) if rules else (BargainRoundPolicy.OPENING,BargainRoundPolicy.STEP)
    rows = []
    role_net = defaultdict(list)
    for folder in folders:
        for path in sorted(folder.glob("*/summary.json")):
            summary = json.loads(path.read_text(encoding="utf-8"))
            result = summary.get("settlement") or {}
            role = summary.get("lobby_role") or "角色待核实"
            if summary.get("room", "新贵场") != room or type(result.get("my_delta")) is not int:
                continue
            role_net[role].append(result["my_delta"])
            if summary.get("recording_continuation"):
                continue
            rank = summary.get("last_visible_final_ranking", [])
            if len(rank) != 4 or next((entry.get("amount") for entry in rank if entry.get("seat") == "1P"), None) != 0:
                continue
            events = [json.loads(line) for line in path.with_name("events.jsonl").read_text(encoding="utf-8").splitlines()]
            trace = read_market_trace(events, opening, step)
            rivals = {entry["seat"]:entry["amount"] for entry in rank if entry.get("seat") != "1P"}
            if trace is None or not all(max((offer.price for offer in trace.offers if offer.seat == i), default=0)
                                        == rivals.get(f"{i+1}P") for i in (1, 2, 3)):
                continue
            rows.append({"recording":f"{folder.name}/{path.parent.name}", "role":role, "events":events,
                         "actual_net":result["my_delta"], "box_value":result["box_value"],
                         "entry":(summary.get("lobby_bankroll_start") or {}).get("shown_entry_fee") or (prices["entry_fee"] if prices else 50_000),
                         "rival_price":max(rivals.values())})

    results = []
    for cap in caps:
        for window in windows:
            plays = []
            for row in rows:
                quote = first_quote(row["events"], cap, window, rules=rules)
                wins = quote is not None and quote["amount"] > row["rival_price"]
                survives = quote is not None and quote["amount"] > row["rival_price"]+step
                take = row["box_value"]-quote["amount"]-quote["fees"]-row["entry"] if wins else row["actual_net"]
                plays.append({**{k:v for k,v in row.items() if k != "events"}, "quote":quote,
                              "delta":take-row["actual_net"], "beats_recorded_rivals":wins,
                              "beats_one_more_increment":survives})
            results.append({"cap":cap, "window_seconds":window, "recordings":len(plays),
                            "offers":sum(bool(play["quote"]) for play in plays),
                            "wins":sum(play["beats_recorded_rivals"] for play in plays),
                            "wins_if_rivals_raise_once_more":sum(play["beats_one_more_increment"] for play in plays),
                            "mean_net_change":round(fmean(play["delta"] for play in plays)) if plays else None,
                            "matches":plays})
    return {"actual_role_net":{role:{"rounds":len(earnings), "mean_net":round(fmean(earnings))}
                                for role,earnings in role_net.items()},
            "replay_assumption":"沿用录像报价和倒计时，在样本画面上复现固定金额试价。另测对手额外加一档。",
            "outcomes":results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", action="append", type=Path, required=True)
    parser.add_argument("--cap", action="append", type=int, required=True)
    parser.add_argument("--window", action="append", type=int, required=True)
    parser.add_argument("--room-prices", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prices = json.loads(args.room_prices.read_text(encoding="utf-8")) if args.room_prices else None
    report = replay(args.data, args.cap, args.window, prices=prices)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({"actual_role_net":report["actual_role_net"],
                      "outcomes":[{k:v for k,v in row.items() if k != "matches"} for row in report["outcomes"]]},
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
