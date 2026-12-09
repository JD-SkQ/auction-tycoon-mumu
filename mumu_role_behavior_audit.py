"""Test whether known opponent roles improve forecasts on later recorded tables."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
from random import Random
from statistics import fmean

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from mumu_auction_role_vision import AUDITED_ROLES, load_templates, recording_roles
from mumu_live_batch import AUTOPLAY_RECORDS
from mumu_reply_windows import RecordedReplies, room_replies
from mumu_role_strategy_eval import ROLES


@dataclass(frozen=True)
class Table:
    tape: RecordedReplies
    roles: tuple[str | None, ...]
    rush: int | None


def observed_rush(summary: dict, events: list[dict]) -> int | None:
    """Use -1 for a visible rush whose winning seat was unavailable."""
    rushes = summary.get("rushes") or ()
    if not rushes and not any(event.get("phase") in ("抢拍阶段", "抢拍提示") for event in events):
        # The final-auction header can omit the round number.
        reached_four = any(event.get("phase") == "线索拍卖" and event.get("round") == 4 for event in events)
        return None if reached_four else -1
    seats = {rush.get("seat") for rush in rushes if rush.get("seat") in ("1P", "2P", "3P", "4P")}
    return int(next(iter(seats))[0])-1 if len(seats) == 1 else -1


def open_tables(active: Path, room: str):
    outputs = active.parent
    config = json.loads((active/(room+"模型发布配置.json")).read_text(encoding="utf-8"))
    folders = (active, *map(Path, config.get("recordings", ())))
    if room == "大众场":
        folders = AUTOPLAY_RECORDS, *folders
    sources = {folder.name:folder for folder in folders}
    terms = json.loads(Path(config["room_prices"]).read_text(encoding="utf-8"))
    opening, step = terms["final_opening"], terms["bid_step"]
    recordings = room_replies(folders, room, opening, step, legacy=AUTOPLAY_RECORDS if room == "大众场" else None)
    templates = load_templates(outputs)
    audit = outputs/"对局统计"/AUDITED_ROLES
    archived = json.loads(audit.read_text(encoding="utf-8")) if audit.is_file() else {}
    template_tables = {row["recording"] for row in archived.get("templates", {}).values()}
    reference = {row["recording"]:[seat["role"] for seat in row["slots"]] for row in archived.get("matches", ())}
    accuracy = Counter()
    coverage = Counter()
    tables = []
    for tape in recordings:
        source, name = tape.identity.split("/", 1)
        folder = sources[source]/name
        summary = json.loads((folder/"summary.json").read_text(encoding="utf-8"))
        events = [json.loads(line) for line in (folder/"events.jsonl").read_text(encoding="utf-8").splitlines()]
        # Only round-one images can enter the forecast, before any rival can end the clue rounds.
        first_round = [row for row in events if row.get("round") == 1 and row.get("phase") != "最终拍卖"]
        roles = tuple(recording_roles(folder, templates, first_round))
        if tape.identity not in template_tables and (truth := reference.get(tape.identity)):
            for observed, actual in zip(roles[1:], truth[1:], strict=True):
                if observed and actual:
                    accuracy["对手有独立角色参考的座位"] += 1
                    accuracy["和独立参考一致"] += observed == actual
        if (own := summary.get("lobby_role")) and roles[0]:
            accuracy["本人有角色读数"] += 1
            accuracy["和本人大厅角色一致"] += own == roles[0]
            if own != roles[0]:
                accuracy["因座位冲突排除"] += 1
                continue
        count = sum(role is not None for role in roles[1:])
        coverage[count] += 1
        if count >= 2:
            tables.append(Table(tape, roles, observed_rush(summary, events)))
    return tables, opening, step, {
        "可复核终拍录像":len(recordings), "首轮识别出的对手角色数分布":dict(coverage), "识别复核":dict(accuracy),
    }


def gain_report(rows):
    if not rows:
        return {"留出录像":0, "留出观测":0}
    by_table = defaultdict(list)
    for recording, truth, plain, role in rows:
        by_table[recording].append((role-truth)**2 - (plain-truth)**2)
    deltas = [fmean(values) for values in by_table.values()]
    rng = Random(41229)
    draws = sorted(fmean(rng.choices(deltas, k=len(deltas))) for _ in range(2000)) if len(deltas) > 1 else []
    return {"留出录像":len(by_table), "留出观测":len(rows),
            "场上发生比例":round(fmean(row[1] for row in rows), 5),
            "基准Brier":round(fmean((truth-plain)**2 for _,truth,plain,_ in rows), 5),
            "加入补充信息Brier":round(fmean((truth-role)**2 for _,truth,_,role in rows), 5),
            "按桌等权误差变化":round(fmean(deltas), 5),
            "按桌重采样95%区间":([round(draws[50],5),round(draws[1949],5)] if draws else None)}


def role_features(table):
    counts = Counter(table.roles[1:])
    return [counts[role] for role in (*ROLES, None)]


def fit_comparison(train, test, baseline, regularization=.15):
    _, x, roles, labels = (np.asarray(column) for column in zip(*train, strict=True))
    _, xt, roles_t, held = (np.asarray(column) for column in zip(*test, strict=True))
    if len(np.unique(labels)) < 2:
        return {"留出观测":len(test), "拟合局面的结果类别不足": True}
    scaler = StandardScaler().fit(x)
    x, xt = scaler.transform(x), scaler.transform(xt)
    # The role term is deliberately weaker than the current observable price and clock.
    model = LogisticRegression(C=regularization).fit(np.column_stack((x, roles*.5)), labels)
    with_roles = model.predict_proba(np.column_stack((xt, roles_t*.5)))[:,1]
    without_roles = (LogisticRegression(C=regularization).fit(x, labels).predict_proba(xt)[:,1]
                     if baseline else np.full(len(held), (labels.sum()+1)/(len(labels)+2)))
    return gain_report([(data[0], float(y), float(p), float(q))
                        for data,y,p,q in zip(test,held,without_roles,with_roles,strict=True)])


def rush_rows(tables):
    return [(table.tape.identity, [0.], role_features(table), int(table.rush not in (0, None)))
            for table in tables if table.rush not in (-1, 0)]


def rush_identity(tables, held):
    train = [table for table in tables if table.rush in (1, 2, 3) and all(table.roles[1:])]
    test = [table for table in held if table.rush in (1, 2, 3) and all(table.roles[1:])]
    if len(train) < 12 or len(test) < 4:
        return {"拟合抢拍录像":len(train), "留出抢拍录像":len(test)}
    exposure = Counter(role for table in train for role in table.roles[1:])
    rushed = Counter(table.roles[table.rush] for table in train)
    positions = Counter(table.rush for table in train)
    seats = (1, 2, 3)
    prior = {seat:(positions[seat]+3)/(len(train)+9) for seat in seats}
    rows = []
    for table in test:
        posterior = []
        for seat in seats:
            role = table.roles[seat]
            propensity = (rushed[role]+16/3)/(exposure[role]+16)
            posterior.append(prior[seat]*propensity)
        total = sum(posterior)
        rows.extend((table.tape.identity, float(seat == table.rush), prior[seat], value/total)
                    for seat,value in zip(seats,posterior,strict=True))
    report = gain_report(rows)
    report["拟合抢拍录像"] = len(train)
    report["训练角色抢拍频次与先验"] = {role: {"席位数":total,"抢拍":rushed[role],
                                                "平滑比例":round((rushed[role]+16/3)/(total+16),4)}
                                         for role,total in exposure.most_common()}
    return report


def reply_rows(tables, opening, step):
    for table in tables:
        for bid in table.tape.cases:
            if bid.lead_seat != 0 or type(bid.clock) is not int or bid.clock < 5:
                continue
            history = bid.history
            features = [(bid.price-opening)/step, bid.clock, bid.bidders,
                        history.recent_quotes if history else 0, bool(history and history.previous_jump)]
            followed = bool(bid.reply and bid.reply.delay is not None and bid.reply.delay <= 5)
            yield table.tape.identity, features, role_features(table), int(followed)


def quote_history_rows(rows):
    return [(recording, features[:3], features[3:], followed) for recording,features,_,followed in rows]


def run(active, room):
    tables, opening, step, report = open_tables(active, room)
    cut = len(tables) * 3 // 4
    if cut < 12 or len(tables)-cut < 4:
        return {**report, "可分析录像":len(tables), "可拟合与留出的录像不足":True}
    earlier, later = tables[:cut], tables[cut:]
    report.update({"拟合录像":[row.tape.identity for row in earlier], "留出录像":[row.tape.identity for row in later],
                   "首轮席位角色":{row.tape.identity:row.roles for row in tables}})
    report["已发生抢拍时预测是哪个对手"] = rush_identity(earlier, later)
    replies_early, replies_late = list(reply_rows(earlier,opening,step)), list(reply_rows(later,opening,step))
    for label, first, last, compare in (
        ("从阵容预测是否记录到对手抢拍", rush_rows(earlier), rush_rows(later), False),
        ("从阵容预测我方领先后五秒是否被跟价", replies_early, replies_late, True),
        ("在价位和时钟之外加入近期出价节奏", quote_history_rows(replies_early), quote_history_rows(replies_late), True),
    ):
        report[label] = (fit_comparison(first,last,compare) if len(first) >= 12 and len(last) >= 4 else
                         {"拟合观测":len(first), "留出观测":len(last), "可复核时点不足":True})
    report["抢拍标签来源"] = "有抢拍席号时按实录座位核对；没有抢拍记录且进入第四回合线索拍卖时记为未观察到抢拍。"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--active", type=Path, required=True)
    parser.add_argument("--rooms", nargs="+", choices=("大众场", "新贵场", "富豪场"),
                        default=("大众场", "新贵场", "富豪场"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    report = {}
    for room in args.rooms:
        data = report[room] = run(args.active.resolve(), room)
        print(room, {key:value for key,value in data.items() if key not in ("拟合录像","留出录像","首轮席位角色")}, flush=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
