"""Associate public auction portraits with seats in saved recordings."""

from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np

from mumu_elite_rollout import elite_rounds


AUDITED_ROLES = "新贵场44局-公开角色席位与抢拍逐帧审计.json"
ROLE_TEMPLATES = (
    ("星见雅", "新贵场-手动录像-20261203-175903/第01局-第01次/frame-0007.jpg", 3),
    ("卡芙卡", "新贵场-进行中补录-20261203-182216/第01局-第01次/frame-0020.jpg", 4),
    ("挽昼", "新贵场优先自动-2026-12-03/第06局-第06次/frame-0011.jpg", 3),
    ("叶瞬光", "新贵场-进行中补录-20261203-182216/第01局-第01次/frame-0020.jpg", 3),
    ("蕾米埃尔", "新贵场-价格核对-2026-12-03/第02局-第02次/frame-0011.jpg", 3),
    ("佩洛伊斯", "新贵场-价格核对-2026-12-03/第02局-第02次/frame-0011.jpg", 1),
    ("南宫羽", "新贵场优先自动-2026-12-03/第07局-第07次/frame-0010.jpg", 4),
    ("薇薇安", "新贵场优先自动-2026-12-03/第16局-第17次/frame-0011.jpg", 3),
    ("赛维里安", "新贵场-价格核对-2026-12-03/第02局-第02次/frame-0011.jpg", 4),
    ("妮可", "新贵场优先自动-2026-12-03/第17局-第18次/frame-0011.jpg", 3),
    ("菲欧妮", "新贵场优先自动-2026-12-03/第14局-第15次/frame-0011.jpg", 2),
    ("艾莲", "新贵场优先自动-2026-12-03/第10局-第10次/frame-0010.jpg", 4),
    ("妮可", "新贵场优先自动-2026-12-03/第36局-第38次/frame-0152.jpg", 2),
    ("南宫羽", "新贵场优先自动-2026-12-03/第36局-第38次/frame-0152.jpg", 3),
    ("叶瞬光", "新贵场优先自动-2026-12-03/第36局-第38次/frame-0152.jpg", 4),
)


def frame_at(path: Path):
    if not path.is_file():
        return None
    image = cv2.imdecode(np.fromfile(path,np.uint8), cv2.IMREAD_COLOR)
    return image if image is not None and image.shape[:2] == (720, 1280) else None


def portraits(frame):
    for y in (145, 258, 371, 484):
        crop = cv2.resize(frame[y-27:y+28,74:126], (24,24), interpolation=cv2.INTER_AREA).astype(np.float32)
        yield (crop-crop.mean(axis=(0,1)))/max(20,crop.std())


def recognize_portraits(frame, templates):
    for portrait in portraits(frame):
        ranking = [(min(float(np.mean((portrait-reference)**2)) for reference in variants), name)
                   for name,variants in templates.items()]
        ranking.sort(key=lambda pair:pair[0])
        distance, name = ranking[0]
        yield name if distance <= .24 and ranking[1][0]-distance >= .075 else None


@lru_cache(maxsize=4)
def load_templates(outputs: Path):
    audit = outputs/"对局统计"/AUDITED_ROLES
    refs = ROLE_TEMPLATES
    if audit.is_file():
        review = json.loads(audit.read_text(encoding="utf-8"))
        refs = tuple((row["role"], f"{row['recording']}/{row['frame']}", row["seat"])
                     for row in review["templates"].values())
    templates = {}
    for role,path,seat in refs:
        frame = frame_at(outputs/path)
        if frame is not None:
            templates.setdefault(role,[]).append(tuple(portraits(frame))[seat-1])
    return templates


def recording_roles(folder, templates, rows):
    if len(templates) < 2:
        return [None]*4
    votes = [Counter() for _ in range(4)]
    for stage in ("线索购买", "公共线索", "线索拍卖", "最终拍卖"):
        # Limiting each phase to its first few unobstructed snapshots avoids letting one long phase dominate.
        eligible = [row for row in rows if row.get("phase") == stage and row.get("image")]
        for row in eligible[:4]:
            if (frame := frame_at(folder/row["image"])) is not None:
                for score, role in zip(votes, recognize_portraits(frame, templates), strict=True):
                    if role:
                        score[role] += 1
    result = []
    for score in votes:
        choices = score.most_common(2)
        if choices and choices[0][1] >= 2 and (len(choices) == 1 or choices[0][1] > 2*choices[1][1]):
            result.append(choices[0][0])
        else:
            result.append(None)
    return result


def public_seat_roles(folder, rows, own_role):
    try:
        templates = load_templates(Path(__file__).resolve().parent/"outputs")
        roles = recording_roles(folder, templates, rows)
    except (OSError, KeyError, ValueError, cv2.error):
        return [own_role,None,None,None]
    if own_role and roles[0] not in (None,own_role):
        return [own_role,None,None,None]
    return [own_role or roles[0], *roles[1:]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    active = args.config.parent.resolve()
    outputs = active.parent
    folders = (active, *map(Path,cfg["recordings"]))
    by_name = {folder.name:folder for folder in folders}
    templates = load_templates(outputs)
    known = Counter()
    rosters = {}
    audit = outputs/"对局统计"/AUDITED_ROLES
    accepted = {}
    template_rounds = {path.rsplit("/",1)[0] for _,path,_ in ROLE_TEMPLATES}
    if audit.is_file():
        review = json.loads(audit.read_text(encoding="utf-8"))
        accepted = {item["recording"]:[slot["role"] for slot in item["slots"]] for item in review["matches"]}
        template_rounds = {item["recording"] for item in review["templates"].values()}
    for round_ in elite_rounds(folders):
        root, match = round_.key.split("/",1)
        folder = by_name[root]/match
        rows = [json.loads(line) for line in (folder/"events.jsonl").read_text(encoding="utf-8").splitlines()]
        roles = recording_roles(folder,templates,rows)
        confirmed = round_.summary.get("lobby_role")
        if confirmed and round_.key not in template_rounds:
            known["总数"] += 1
            known["识别"] += roles[0] is not None
            known["匹配"] += roles[0] == confirmed
        if round_.key in accepted:
            rosters[round_.key] = accepted[round_.key]
        elif confirmed and roles[0] is not None and roles[0] != confirmed:
            continue
        else:
            rosters[round_.key] = [confirmed or roles[0], *roles[1:]]
    report = {"本人角色留出核对":dict(known), "有识别结果的对手席位":sum(role is not None for row in rosters.values() for role in row[1:]),
              "对手席位总数":3*len(rosters), "席位角色":rosters}
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
