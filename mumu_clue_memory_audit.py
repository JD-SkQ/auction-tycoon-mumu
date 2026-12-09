"""Replay clue memory and cross-check selectors against settled boards."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import fmean

from mumu_box_value import GRADES
from mumu_clue_sim import effect
from mumu_elite_rollout import EliteGuide, EliteRollout, PublicClueRollout, elite_rounds
from mumu_live_batch import AUTOPLAY_RECORDS, read_journal
from mumu_market_replay import ranked_amounts


def selector_check(kind, metric, value, layout, catalog):
    pieces = layout.get("items", ())
    if not pieces or layout.get("assigned_cells") != layout.get("occupied_cells"):
        return "盘面证据不足"
    if kind == "最高品质":
        if not all(not piece.get("rarity_source") and piece.get("rarity") in GRADES for piece in pieces):
            return "独立品质证据不足"
        score = lambda piece: GRADES.index(piece["rarity"])
    else:
        score = lambda piece: piece["width"] * piece["height"]
    highest = max(map(score, pieces))
    selected = [piece for piece in pieces if score(piece) == highest]
    if metric == "占格数":
        candidates = {piece["width"]*piece["height"] for piece in selected}
    else:
        candidates = {item.price for piece in selected for item in catalog.get((piece["width"], piece["height"]), ())
                      if piece.get("rarity_source") or piece.get("rarity") is None or item.rarity == piece["rarity"]}
    return "与独立结算相容" if value in candidates else "与独立结算冲突"


def checked_selectors(folder, catalog):
    results = []
    for path in folder.glob("第*局-第*次/summary.json"):
        try:
            summary = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        layout = summary.get("settlement_layout") or {}
        for row in summary.get("public_clues", ()):
            if not row.get("clue"):
                continue
            clue = effect(row["clue"]["text"])
            selector, metric, value = (clue[key] for key in ("selector","metric","value"))
            if selector not in ("占格最多", "最高品质") or metric not in ("价值", "占格数") or type(value) is not int:
                continue
            results.append({"对局":f"{folder.name}/{path.parent.name}", "回合":row.get("round"),
                            "线索":clue["text"], "口径":selector, "指标":metric,
                            "验证":selector_check(selector, metric, value, layout, catalog)})
    return results


def compare_tape(events, old, corrected):
    band = None
    for row in events:
        if row.get("model_bid") or row.get("model_clue"):
            continue
        corrected.observe(row)
        old.visible.observe(row)
        if row.get("phase") != "最终拍卖":
            old.clues.observe({k:v for k,v in row.items() if k != "seconds"})
            continue
        if row.get("estimate"):
            band = row["estimate"]
        timer = row.get("timer")
        ranks = ranked_amounts(row.get("leaderboard", ()))
        panel = row.get("my_bid_panel") or {}
        if (type(timer) is not int or not 0 < timer <= 10 or ranks is None or ranks["1P"]
                or panel.get("highest") != max(ranks.values()) or type(panel.get("attempts_left")) is not int
                or panel["attempts_left"] <= 0):
            continue
        quote = {**row, "estimate":band}
        board = corrected.visible.latest_board
        memory = corrected.clues.board_memory
        return {"时点":row["seconds"], "倒计时":timer,
                "旧实盘估值":round(fmean(old.box_values(quote))), "补上时间后的估值":round(fmean(corrected.box_values(quote))),
                "旧实盘可用藏品":len(old.clues.board_memory.items(old.visible.latest_board, old.catalog)),
                "补上时间后可用藏品":len(memory.items(board, corrected.catalog)),
                "已核实选择器线索":list(corrected.clues.confirmed_selectors()),
                "单件价值提供的整箱下界":corrected.clues.selector_price_floor(corrected.prior)}
    return None


def replay(rows, parts, *, public: bool):
    totals = []
    comparisons = []
    for path, box, role in rows:
        if len(totals) >= 8:
            step, jump = (20_000, 100_000) if public else (250_000, 1_000_000)
            guides = [EliteGuide(*parts, 0, role=role, step=step, jump=jump, totals=tuple(totals),
                                 reference_lower_only=public) for _ in range(2)]
            if difference := compare_tape(read_journal(path), *guides):
                comparisons.append({"对局":f"{path.parent.parent.name}/{path.parent.name}", "结算价":box, **difference})
        totals.append(box)
    def accuracy(key):
        error = [row[key]-row["结算价"] for row in comparisons]
        return {"平均偏差":round(fmean(error)), "平均绝对误差":round(fmean(map(abs,error)))} if error else {}
    return {"可复算盘面数":len(comparisons), "可用藏品增加的盘面数":sum(row["补上时间后可用藏品"] > row["旧实盘可用藏品"]
                                                                              for row in comparisons),
            "旧实盘估值":accuracy("旧实盘估值"), "补上时间后的估值":accuracy("补上时间后的估值"), "逐局":comparisons}


def main():
    from mumu_value_calibration import public_rows

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--active", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    active = args.active.resolve()
    elite = EliteRollout(active/"新贵场模型发布配置.json", active)
    elite.policy(2_000_000, [])
    public = PublicClueRollout(active/"大众场模型发布配置.json", active)
    guide = public.guide(AUTOPLAY_RECORDS, "挽昼")
    folders = {folder.name:folder for folder in elite.folders}
    elite_rows = []
    for row in elite_rounds(elite.folders):
        parent, name = row.key.split("/", 1)
        value = row.summary["settlement"].get("box_value")
        if type(value) is int and value > 0 and not row.summary.get("recording_continuation"):
            elite_rows.append((folders[parent]/name/"events.jsonl", value, row.summary.get("lobby_role") or "通用角色"))
    checks = [row for folder in (AUTOPLAY_RECORDS, active) for row in checked_selectors(folder, guide.catalog)]
    report = {"口径":"用同一个图鉴先验、此前已结算盘面和同一出价时点，比较是否向估值器传入时间",
              "大众场":replay(public_rows((AUTOPLAY_RECORDS, active)), public.parts, public=True),
              "新贵场":replay(elite_rows, elite.parts, public=False),
              "选择器核对":dict(Counter(row["验证"] for row in checks)), "选择器逐条":checks}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    for room in ("大众场","新贵场"):
        print(room, {k:v for k,v in report[room].items() if k != "逐局"}, flush=True)
    print(report["选择器核对"], flush=True)


if __name__ == "__main__":
    main()
