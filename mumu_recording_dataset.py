"""Index archived MuMu clips and export their captured match observations with provenance."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path

from mumu_box_value import complete_settlement
from mumu_clue_observer import PLAYED_PHASE_VALUES
from mumu_clue_receipts import AuctionReceiptRecovery
from mumu_elite_rollout import recorded_rounds
from mumu_market_replay import ranked_amounts


VIDEO_EXTENSIONS = {".avi", ".mp4", ".mkv"}
LEGACY_ROOMS = {"大众场-50场-2026-12-03": "大众场", "mumu-v2-1796226093979": "大众场",
                "新贵场-价格核对-2026-12-03": "新贵场"}
SETTLEMENT_FIELDS = ("box_value", "winner_cost", "winner_net", "my_delta", "own_won", "outcome")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def add_line(stream, row: dict) -> None:
    stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"))+"\n")


def room_rank(summary: dict):
    ranks = ranked_amounts(summary.get("last_visible_final_ranking", ()))
    if ranks is None or not any(ranks.values()):
        return None, None
    highest = max(ranks.values())
    places = [seat for seat, price in ranks.items() if price == highest]
    return highest, places[0] if len(places) == 1 else None


def index_clips(project: Path):
    video_root = project/"对局录像"
    videos = {path.resolve(): path.stat() for path in video_root.rglob("*")
              if path.suffix.lower() in VIDEO_EXTENSIONS and path.is_file()}
    sources_by_video = defaultdict(list)
    merged = {}
    candidates = [*project.joinpath("outputs").iterdir()]
    for group in candidates:
        if not group.is_dir() or not (video_root/group.name).is_dir():
            continue
        for path, summary, continuation in recorded_rounds(group):
            if continuation is not None:
                merged[path.resolve()] = continuation.resolve(), summary
    missing = []
    for path in project.joinpath("outputs").glob("*/*/summary.json"):
        try:
            summary = read_json(path)
        except (OSError, ValueError):
            continue
        if not (recording := summary.get("recording")):
            continue
        raw = Path(recording).resolve()
        if raw not in videos:
            group = path.parent.parent.name
            guesses = (video_root/group/path.parent.name/raw.name, video_root/group/raw.name)
            raw = next((guess for guess in guesses if guess in videos), raw)
        if raw not in videos:
            missing.append({"summary":str(path), "referenced_video":recording})
            continue
        sources_by_video[raw].append((path, summary))
    return videos, sources_by_video, merged, missing


def export_events(destination, match_id: str, sources: list[Path]):
    observed = Counter()
    errors = 0
    mapped = 0
    receipt_count = 0
    entry_steps = {}
    offset = 0.
    for clip_part, path in enumerate(sources, 1):
        receipts = AuctionReceiptRecovery()
        last = offset
        if not path.is_file():
            continue
        with path.open(encoding="utf-8-sig") as stream:
            for line, source_record in enumerate(stream, 1):
                if not source_record.strip():
                    continue
                try:
                    row = json.loads(source_record)
                    if not isinstance(row, dict) or type(row.get("seconds")) not in (int, float):
                        raise ValueError("invalid event")
                except ValueError:
                    errors += 1
                    continue
                seconds = offset+row["seconds"]
                last = max(last, seconds)
                observed[row.get("phase") or "未知"] += 1
                if step := (row.get("entry_observation") or {}).get("name"):
                    entry_steps.setdefault(step, round(seconds, 3))
                original_slot = row.get("auction_reordered_slot")
                row = receipts.observe(row)
                fix = row.get("auction_reordered_slot") if not original_slot else None
                if fix is not None:
                    mapped += 1
                if (row.get("auction_award") or {}).get("source") == "录像补核":
                    receipt_count += 1
                add_line(destination, {"match_id":match_id, "clip_part":clip_part, "source_line":line,
                                       "match_seconds":round(seconds, 3), "observation":row,
                                       **({"auction_reordered_slot":fix} if fix is not None else {})})
        offset = last+.1
    return dict(observed), errors, mapped, receipt_count, entry_steps


def export(project: Path, target: Path) -> dict:
    target.mkdir(parents=True, exist_ok=True)
    video_root = project/"对局录像"
    videos, sources_by_video, merged, missing = index_clips(project)
    continuation_dirs = {directory for directory, _ in merged.values()}
    clip_counts = Counter()
    match_counts = Counter()
    auction_receipts_recovered = 0
    with ((target/"录像索引.jsonl").open("w", encoding="utf-8") as index,
          (target/"对局.jsonl").open("w", encoding="utf-8") as matches,
          gzip.open(target/"时间线.jsonl.gz", "wt", encoding="utf-8", compresslevel=2) as events):
        for video, metadata in sorted(videos.items()):
            clip_id = video.relative_to(video_root).as_posix()
            candidates = sources_by_video.get(video, [])
            candidates.sort(key=lambda pair: (pair[0].resolve() in merged,
                (pair[0].with_name("events.jsonl")).is_file(), bool(pair[1].get("settlement_frame")),
                (pair[1].get("recording_verification") or {}).get("readable", False)), reverse=True)
            path, source = candidates[0] if candidates else (None, {})
            if path is None:
                clip_status = "无结构化记录"
            elif source.get("recording_status") == "录制中":
                clip_status = "录制中"
            elif path.parent.resolve() in continuation_dirs:
                clip_status = "补录，已并入正片"
            elif not path.with_name("events.jsonl").is_file():
                clip_status = "仅摘要"
            else:
                clip_status = "有采集时间线"
            clip_counts[clip_status] += 1
            add_line(index, {"clip_id":clip_id, "recording":str(video), "bytes":metadata.st_size,
                             "status":clip_status, "summary_sources":[str(p) for p,_ in candidates],
                             "verification":source.get("recording_verification")})
            if path is None or clip_status == "录制中" or path.parent.resolve() in continuation_dirs:
                continue
            continuation, summary = merged.get(path.resolve(), (None, source))
            result = summary.get("settlement") or {}
            room = summary.get("room") or LEGACY_ROOMS.get(clip_id.split("/", 1)[0])
            start = (summary.get("lobby_bankroll_start") or {}).get("wallet")
            end = (summary.get("lobby_bankroll_return") or {}).get("wallet")
            change = end-start if type(start) is int and type(end) is int else None
            highest, winner = room_rank(summary)
            paths = [path.with_name("events.jsonl")]
            if continuation is not None:
                paths.append(continuation/"events.jsonl")
            phase_counts, errors, mapped, recovered_receipts, entry_steps = export_events(events, clip_id, paths)
            settled = complete_settlement(result)
            verified = (settled and change is not None and change == result.get("my_delta")
                        and (summary.get("recording_verification") or {}).get("readable") is True)
            match_data = any(phase in PLAYED_PHASE_VALUES for phase in phase_counts)
            entry_demo = bool(entry_steps) and not match_data
            status = "进场演示" if entry_demo else "结算和余额核对" if verified else "留待核对"
            match_counts["大厅" if entry_demo else room or "未确认场次", status] += 1
            auction_receipts_recovered += recovered_receipts
            add_line(matches, {"match_id":clip_id, "room":room, "role":summary.get("lobby_role"),
                               "video":str(video), "summary":str(path), "events":[str(p) for p in paths],
                               "phase_counts":phase_counts, "event_errors":errors, "recovered_auction_slot_frames":mapped,
                               "recovered_auction_receipts":recovered_receipts,
                               "match_data":match_data, **({"entry_steps":entry_steps} if entry_steps else {}),
                               "settlement_complete":settled,
                               "settlement_wallet_verified":verified, "wallet_start":start, "wallet_end":end,
                               "wallet_delta":change, "last_visible_highest_bid":highest, "visible_leader":winner,
                               "settlement":{key:result[key] for key in SETTLEMENT_FIELDS if key in result},
                               "clue_decisions":summary.get("clue_decisions", []),
                               "public_clues":summary.get("public_clues", []), "clue_trials":summary.get("clue_trials", []),
                               "visible_clue_bids":summary.get("visible_clue_bids", []),
                               "rushes":summary.get("rushes", []), "final_bid_terms":summary.get("final_bid_terms")})
    return {"created_at":datetime.now(timezone.utc).isoformat(), "录像总数":len(videos),
            "录像状态":dict(clip_counts), "对局状态":[{"场次":room, "状态":state, "局数":n}
                                                   for (room,state),n in sorted(match_counts.items())],
            "已补核竞价回执":auction_receipts_recovered,
            "引用录像未找到":missing}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    manifest = export(args.project.resolve(), args.target.resolve())
    text = json.dumps(manifest, ensure_ascii=False, indent=2)+"\n"
    args.target.joinpath("提取说明.json").write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
