"""Compare room earnings using current-model rounds with verified wallet receipts."""

import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import random
from statistics import fmean

from mumu_elite_match_review import unaffordable_final_offer
from mumu_elite_rollout import recorded_events, verified_room_rounds
from mumu_live_batch import read_journal


def model_at_start(row: dict) -> str | None:
    rollout = row.get("royal_rollout") or row.get("elite_rollout") or {}
    return rollout.get("trained_model") or row.get("bargain_model") or row.get("clue_model")


def winning_forecast(events: list[dict], result: dict) -> dict | None:
    if result.get("own_won") is not True:
        return None
    notes = [row["model_bid"] for row in events if row.get("model_bid")]
    receipt = next((note for note in reversed(notes) if note.get("status") == "出价回执已确认"), None)
    if receipt is None:
        return None
    decision = next((note for note in reversed(notes) if note.get("status") == "按平均净收益出价"
                     and (note.get("bid_number"), note.get("target")) == (receipt["bid_number"], receipt["target"])), None)
    if decision is None or decision.get("if_won_total_cost") != result.get("winner_cost"):
        return None
    samples = decision.get("box_price_samples") or ()
    box = result["box_value"]
    return {"确认报价": receipt["target"], "报价序号": receipt["bid_number"], "真实箱值": box,
            "估计均值": decision.get("estimated_value"), "模型原报亏损概率": decision.get("win_loss_risk"),
            "估值最低样本": round(min(samples)) if samples else None,
            "真实箱值低于全部样本": box < min(samples) if samples else None}


def records(folder: Path, room: str, model: str, role: str) -> list[dict]:
    journal = read_journal(folder / "batch.jsonl")
    starts = {row["folder"]: row for row in journal if row["event"] == "开始一局"}
    ends = {row["folder"]: row for row in journal if row["event"] == "完成一局"}
    rows = []
    for match in verified_room_rounds((folder,), room):
        name = Path(match.key).name
        start, end = starts.get(name, {}), ends.get(name, {})
        summary = match.summary
        if model_at_start(start) != model or start.get("character") != role or end.get("character") != role:
            continue
        net = summary["settlement"]["my_delta"]
        wallet = summary["lobby_bankroll_start"]["wallet"]
        if net != end.get("observed_wallet_delta") or net != (end.get("settlement") or {}).get("my_delta"):
            continue
        first = datetime.fromisoformat(start["time"])
        last = datetime.fromisoformat(end.get("original_finished_at") or end["time"])
        seconds = (last - first).total_seconds()
        if not 0 < seconds <= 900 or wallet != start.get("wallet"):
            continue
        result = summary["settlement"]
        terms = summary.get("final_bid_terms") or {}
        path = folder / name / "summary.json"
        continuation = summary.get("recording_continuation")
        events = recorded_events(path, folder / continuation if continuation else None)
        rows.append({
            "局次": end["goal_net"]["confirmed_rounds"], "开局时间": start["time"], "结算时间": last.isoformat(),
            "钱包": wallet, "净收益": net, "耗时秒": seconds, "中标": result.get("own_won"),
            "入场费": start.get("profit_entry_fee"),
            "线索和抢拍支出": (summary.get("clue_cost_receipt") or {}).get("displayed_total"),
            "明确缺钱无法首报": unaffordable_final_offer(events, terms),
            "成交总成本": result.get("winner_cost"), "中标方净收益": result.get("winner_net"),
            "实际中标时预测": winning_forecast(events, result),
            "尝试目录": name,
        })
    return sorted(rows, key=lambda row: row["局次"])


def coins_per_hour(rows: list[dict]) -> float:
    return 3600 * sum(row["净收益"] for row in rows) / sum(row["耗时秒"] for row in rows)


def describe(rows: list[dict]) -> dict:
    if not rows:
        return {"局数": 0}
    wins = [row["净收益"] for row in rows if row["中标"] is True]
    losses = [row["净收益"] for row in rows if row["中标"] is False]
    paid = [row["线索和抢拍支出"] for row in rows if type(row["线索和抢拍支出"]) is int]
    running = peak = drawdown = 0
    for row in rows:
        running += row["净收益"]
        peak = max(peak, running)
        drawdown = max(drawdown, peak - running)
    return {
        "局数": len(rows), "首末局次": [rows[0]["局次"], rows[-1]["局次"]],
        "首末时间": [rows[0]["开局时间"], rows[-1]["结算时间"]],
        "净收益": running, "平均局长秒": round(fmean(row["耗时秒"] for row in rows), 1),
        "每小时净收益": round(coins_per_hour(rows)), "最大回撤": drawdown,
        "中标局数": len(wins), "中标净收益合计": sum(wins), "未中标净收益合计": sum(losses),
        "入场费局数": dict(Counter(row["入场费"] for row in rows)),
        "付费可核实局数": len(paid), "线索和抢拍支出合计": sum(paid),
        "明确缺钱无法首报局次": [row["局次"] for row in rows if row["明确缺钱无法首报"]],
    }


def block_rate_samples(rows: list[dict], randomizer: random.Random, size: int, count: int) -> list[float]:
    if len(rows) < size:
        return []
    starts = range(len(rows) - size + 1)
    result = []
    for _ in range(count):
        draw = []
        while len(draw) < len(rows):
            first = randomizer.choice(starts)
            draw.extend(rows[first:first + size])
        result.append(coins_per_hour(draw[:len(rows)]))
    return result


def compare(elite: list[dict], royal: list[dict]) -> dict:
    generator = random.Random(870)
    results = {}
    for block_size in (4, 8):
        left = block_rate_samples(elite, generator, block_size, 3000)
        right = block_rate_samples(royal, generator, block_size, 3000)
        gaps = sorted(e - r for e, r in zip(left, right))
        if gaps:
            results[str(block_size)] = {
                "小时差90%区间": [round(gaps[int(p * (len(gaps) - 1))]) for p in (0.05, 0.95)],
                "新贵小时收益更高的重抽比例": round(sum(gap > 0 for gap in gaps) / len(gaps), 3),
            }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--elite-model", required=True)
    parser.add_argument("--royal-model", required=True)
    parser.add_argument("--role", default="艾莲")
    parser.add_argument("--through", required=True, type=int)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    models = {"新贵场": args.elite_model, "富豪场": args.royal_model}
    rows = {room: [row for row in records(args.folder, room, model, args.role) if row["局次"] <= args.through]
            for room, model in models.items()}
    if not all(rows.values()):
        parser.error("两场都需要至少一局模型、角色、录像与钱包净额一致的记录")
    bands = {}
    for lower, upper in ((9_500_000, 14_000_000), (10_000_000, 14_000_000)):
        same_wallet = {room: [row for row in played if lower <= row["钱包"] <= upper]
                       for room, played in rows.items()}
        bands[f"{lower}-{upper}"] = {"分场": {room: describe(played) for room, played in same_wallet.items()},
                                      "分块重抽": compare(same_wallet["新贵场"], same_wallet["富豪场"])}
    report = {"角色": args.role, "模型": models, "冻结到局次": args.through,
              "口径": "净额经结算与大厅钱包交叉核对。每小时按开始一局到结算的记录用时累计，排除日程停机空档。"
                      "历史场次分开运行，分块重抽只反映各自历史窗口内的波动。",
              "当前模型全部": {room: describe(played) for room, played in rows.items()},
              "各场最近20局": {room: describe(played[-20:]) for room, played in rows.items()},
              "开局本金区间": bands, "逐局": rows}
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "逐局"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
