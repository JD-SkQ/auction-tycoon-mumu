"""Count matching appearances in saved settlement boards."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from mumu_artwork import ARTWORK_TEMPLATES, ArtworkFallback, ArtworkTemplate, item_texture, load_artwork_templates, save_artwork_templates
from mumu_auction import same_final_header
from mumu_clue_observer import (
    BOARD_IMAGE, SETTLEMENT_BOARD_X, SETTLEMENT_BOARD_Y, SETTLEMENT_GRID_STEP, Trace, audit_settlements,
    board, board_artwork, board_item_region, settlement_item_position, settlement_layout,
)
from mumu_box_value import CATALOG_PATH, CatalogItem, match_order, read_catalog
from mumu_catalog_box import Layout, Slot, feasible_prices, layouts_from_audit
from mumu_clue_sim import public_clue_reads


@dataclass(frozen=True)
class Appearance:
    match: str
    item: dict
    frame: str
    features: tuple[np.ndarray, ...]

    @property
    def key(self) -> tuple[int, int, str | None]:
        return self.item["width"], self.item["height"], self.item["rarity"]

    @property
    def rectangle(self) -> tuple[int, int, int, int]:
        return self.item["top"], self.item["left"], self.item["width"], self.item["height"]

    def reference(self) -> dict:
        return {"match": self.match, "frame": self.frame, "row": self.item["top"], "column": self.item["left"]}


def item_feature(frame: np.ndarray, item: dict) -> np.ndarray | None:
    def edge(origin: int, index: int) -> int:
        return origin + round(index*SETTLEMENT_GRID_STEP)

    top, left = item["top"]-1, item["left"]-1
    x0, x1 = edge(SETTLEMENT_BOARD_X, left)+3, edge(SETTLEMENT_BOARD_X, left+item["width"])-3
    y0, y1 = edge(SETTLEMENT_BOARD_Y, top)+3, edge(SETTLEMENT_BOARD_Y, top+item["height"])-3
    if not (0 <= x0 < x1 <= frame.shape[1] and 0 <= y0 < y1 <= frame.shape[0]):
        return None
    return item_texture(frame[y0:y1, x0:x1])


def auction_item_feature(frame: np.ndarray, item: dict) -> np.ndarray | None:
    return item_texture(board_item_region(frame, item, 4))


def settlement_video_frames(path: Path, image: np.ndarray) -> list[np.ndarray]:
    summary_file = path.with_name("summary.json")
    event_file = path.with_name("events.jsonl")
    if not summary_file.is_file() or not event_file.is_file():
        return []
    summary = json.loads(summary_file.read_text(encoding="utf-8"))
    video = summary.get("recording")
    if not video or not Path(video).is_file():
        return []
    with event_file.open(encoding="utf-8") as stream:
        event = next((row for line in stream if (row := json.loads(line)).get("image") == path.name), None)
    if event is None:
        return []

    results = []
    panel = np.s_[265:553, 225:535]
    cap = cv2.VideoCapture(video)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            return []
        start = event.get("video_frame", round(event["seconds"] * fps))
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, start-round(.5*fps)))
        for index in range(22):
            ok, frame = cap.read()
            if not ok:
                break
            if index % 3 or frame.shape != image.shape:
                continue
            if cv2.absdiff(image[panel], frame[panel]).mean() <= 5.5:
                results.append(frame)
                if len(results) >= 3:
                    break
    finally:
        cap.release()
    return results


def read_appearances(audit: dict) -> list[Appearance]:
    appearances = []
    for match in sorted(audit["matches"], key=lambda match: match_order(match["match"])):
        path = Path(match["source_frame"])
        if not path.is_file():
            continue
        frame = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            continue
        video_frames = settlement_video_frames(path, frame)
        for item in match["items"]:
            if (feature := item_feature(frame, item)) is not None:
                alternatives = tuple(candidate for frame in video_frames
                                     if (candidate := item_feature(frame, item)) is not None
                                     and float(feature @ candidate) >= .80)
                appearances.append(Appearance(match["match"], item, str(path), (feature, *alternatives)))
    return appearances


def group_appearances(items: list[Appearance], similarity: float = .97, *, use_video: bool = True
                      ) -> list[list[Appearance]]:
    by_shape = defaultdict(list)
    for appearance in items:
        by_shape[appearance.key].append(appearance)
    groups = []
    for pool in by_shape.values():
        observations = len(pool)
        views = max(len(appearance.features) for appearance in pool) if use_video else 1
        matrix = np.stack([appearance.features[i] if i < len(appearance.features) else appearance.features[0]
                           for appearance in pool for i in range(views)])
        distances = np.empty((observations, observations), dtype=matrix.dtype)
        # Bound the allocation for all frame-to-frame comparisons in one block.
        bytes_per_row = observations * views * views * matrix.itemsize
        block = max(1, (64 * 1024 * 1024) // bytes_per_row)
        for start in range(0, observations, block):
            stop = min(start+block, observations)
            comparisons = (matrix[start*views:stop*views] @ matrix.T).reshape(stop-start, views, observations, views)
            best = comparisons.max(axis=(1, 3))
            # A video sample can show a common placeholder while its own icon is loading.
            best[comparisons[:, 0, :, 0] < .80] = 0
            distances[start:stop] = best
        clusters: list[list[int]] = []
        for i, _ in enumerate(pool):
            eligible = [(float(distances[i, group].min()), j) for j, group in enumerate(clusters)
                        if distances[i, group[0]] >= similarity]
            score, selected = max(eligible, default=(0., -1))
            if score >= similarity:
                clusters[selected].append(i)
            else:
                clusters.append([i])
        groups.extend([pool[i] for i in cluster] for cluster in clusters)
    return groups


def appearance_price_evidence(group: list[Appearance], prices: dict) -> tuple[int | None, int]:
    allowed = [(record.match, values) for record in group
               if (values := prices.get(record.match, {}).get(record.rectangle))]
    confirmed = {match for match, values in allowed if len(values) == 1}
    if len(confirmed) < 2:
        return None, 0
    common = set.intersection(*(values for _, values in allowed))
    return (next(iter(common)), len(confirmed)) if len(common) == 1 else (None, 0)


def artwork_templates(groups: list[list[Appearance]], prices: dict | None = None) -> list[ArtworkTemplate]:
    templates = []
    for group in groups:
        width, height, rarity = group[0].key
        if not rarity:
            continue
        labels = defaultdict(set)
        pool = np.stack([feature for record in group for feature in record.features])
        for record in group:
            if category := record.item.get("category"):
                labels[category].add(record.match)
        category = next(iter(labels)) if len(labels) == 1 else ""
        independent = len(labels[category]) if category else 0
        selected = [0]
        coverage = np.einsum("ij,j->i", pool, pool[0])
        while len(selected) < 4:
            index = int(np.argmin(coverage))
            if coverage[index] >= .995:
                break
            selected.append(index)
            coverage = np.maximum(coverage, np.einsum("ij,j->i", pool, pool[index]))
        price, price_references = appearance_price_evidence(group, prices) if prices else (None, 0)
        templates.append(ArtworkTemplate((width, height), rarity, category if independent >= 2 else "",
                                          independent, pool[selected], price, price_references))
    return templates


def public_item_prices(layout: Layout, events_path: Path) -> dict[Slot, int]:
    if not events_path.is_file():
        return {}
    prices = defaultdict(set)
    with events_path.open(encoding="utf-8") as stream:
        reads = public_clue_reads(json.loads(line) for line in stream if line.endswith("\n"))
        for reading in reads:
            if not reading.samples:
                continue
            events, clues = zip(*reading.samples, strict=True)
            clue = clues[0]
            if (clue["metric"] != "价值" or clue["random_items"] != 1 or type(clue["value"]) is not int
                    or clue["filter_types"] or clue["filter_grade"] or clue["filter_cells"] is not None
                    or clue["unresolved_grade"] or clue["selector"] not in ("占格最多", "占格最少")):
                continue
            if events[-1]["seconds"] - events[0]["seconds"] < .25:
                continue
            extreme = max if clue["selector"] == "占格最多" else min
            limit = extreme(slot.width*slot.height for slot in layout.slots)
            slots = [slot for slot in layout.slots if slot.width*slot.height == limit]
            if len(slots) == 1:
                prices[slots[0]].add(clue["value"])
    return {slot: next(iter(values)) for slot, values in prices.items() if len(values) == 1}


def archive_slot_prices(data: dict) -> tuple[int, dict, list[dict]]:
    catalog = read_catalog(CATALOG_PATH)
    sources = {row["match"]: Path(row["source_frame"]) for row in data["matches"]}
    layouts = layouts_from_audit(data)
    prices = {}
    clue_prices = []
    for layout in layouts:
        name = layout.recording.split("/", 1)[1]
        known = public_item_prices(layout, sources[name].with_name("events.jsonl"))
        possible = feasible_prices(layout, catalog, known)
        if possible is not None:
            clue_prices.extend({"match": name, "rectangle": slot.rectangle, "price": price}
                               for slot, price in known.items())
        elif known:
            possible = feasible_prices(layout, catalog)
        if possible is not None:
            prices[name] = {slot.rectangle: available for slot, available in possible.items()}
    return len(layouts), prices, clue_prices


def report_item_prices(data: dict, *, training_through: int | None = None) -> dict:
    layout_count, prices, clue_prices = archive_slot_prices(data)
    appearances = read_appearances(data)
    first = [record for record in appearances if training_through is None or match_order(record.match)[0] <= training_through]
    similarity = .985
    rows = []
    summary = Counter()
    index = defaultdict(list)
    for group in group_appearances(first, similarity):
        pool = [(record, allowed) for record in group if (allowed := prices.get(record.match, {}).get(record.rectangle))]
        by_match = defaultdict(list)
        for record, allowed in pool:
            by_match[record.match].append(allowed)
        common = set.intersection(*(allowed for _, allowed in pool)) if len(by_match) >= 2 else set()
        first_record = group[0]
        index[first_record.key].append((first_record, common, np.stack([feature for record in group for feature in record.features])))
        if len(by_match) < 2:
            continue
        summary["cross_match_groups"] += 1
        summary["single_price_groups"] += len(common) == 1
        summary["conflicting_groups"] += not common
        labels = {record.item["category"] for record in group if record.item.get("category")}
        rows.append({"reference": first_record.reference(), "width": first_record.key[0], "height": first_record.key[1],
                     "rarity": first_record.key[2], "category": next(iter(labels)) if len(labels) == 1 else None,
                     "possible_prices": sorted(common), "independent_settlements": len(by_match),
                     "independent_single_price_settlements": sum(
                         any(len(values) == 1 for values in readings) for readings in by_match.values()),
                     "evidence": [{**record.reference(), "possible_prices": sorted(allowed)} for record, allowed in pool]})
    heldout = []
    if training_through is not None:
        banks = {
            key: (entries, np.cumsum([0, *(len(e[2]) for e in entries[:-1])]), np.concatenate([e[2] for e in entries]))
            for key, entries in index.items()
        }
        for record in appearances:
            if match_order(record.match)[0] <= training_through:
                continue
            allowed = prices.get(record.match, {}).get(record.rectangle)
            bank = banks.get(record.key)
            if not allowed or bank is None:
                continue
            entries, starts, features = bank
            best_scores = (np.stack(record.features) @ features.T).max(axis=0)
            scores = np.maximum.reduceat(best_scores, starts)
            best = int(np.argmax(scores))
            margin = float(scores[best] - max(np.delete(scores, best), default=0))
            prior, predicted, _ = entries[best]
            if scores[best] < similarity or margin < .005 or len(predicted) != 1:
                continue
            value = next(iter(predicted))
            heldout.append({**record.reference(), "template": prior.reference(), "suggested_price": value,
                            "settlement_prices": sorted(allowed), "price_is_compatible": value in allowed,
                            "independently_unique": allowed == predicted,
                            "similarity": round(float(scores[best]), 3)})
    rows.sort(key=lambda row: (len(row["possible_prices"]) != 1, -row["independent_settlements"]))
    return {"settlement_layouts": layout_count, "layouts_with_feasible_prices": len(prices),
            "known_public_item_prices": clue_prices, "appearance_similarity": similarity,
            "training_through": training_through, **summary,
            "heldout_summary": {"matched": len(heldout), "compatible": sum(row["price_is_compatible"] for row in heldout),
                                "independently_unique": sum(row["independently_unique"] for row in heldout)},
            "heldout": heldout, "groups": rows}


def report_appearances(groups: list[list[Appearance]], similarity: float,
                       catalog: dict[tuple[int, int], list[CatalogItem]]) -> dict:
    summaries = []
    forward_matches = forward_conflicts = 0
    inferred = []
    inferred_counts = defaultdict(Counter)
    later_checks = Counter()
    for cluster in groups:
        first = cluster[0]
        width, height, rarity = first.key
        matches = Counter(record.match for record in cluster)
        labels = {record.item["category"] for record in cluster if record.item.get("category")}
        category_name = next(iter(labels)) if len(labels) == 1 else None
        prices = {entry.price for entry in catalog.get((width, height), ())
                  if (not rarity or entry.rarity == rarity) and (not category_name or entry.category == category_name)}
        prior_by_match = defaultdict(set)
        for record in cluster:
            current = record.item.get("category")
            if not current:
                continue
            prior = {label for match, categories in prior_by_match.items() if match_order(match) < match_order(record.match)
                     for label in categories}
            if len(prior) == 1:
                forward_matches += current in prior
                forward_conflicts += current not in prior
            prior_by_match[record.match].add(current)
        earlier = set()
        evidence_matches = sorted(prior_by_match, key=match_order)
        for index, match in enumerate(evidence_matches):
            match_labels = prior_by_match[match]
            if rarity and prices and index >= 2 and len(earlier) == 1 and len(match_labels) == 1:
                later_checks["consistent" if match_labels == earlier else "conflicting"] += 1
            earlier.update(match_labels)
        added = 0
        if rarity and category_name and prices and len(prior_by_match) >= 2:
            for record in cluster:
                if record.item.get("category"):
                    continue
                independent_matches = [match for match in evidence_matches if match != record.match]
                if len(independent_matches) < 2:
                    continue
                inferred.append({**record.reference(), "inferred_category": category_name, "rarity": rarity,
                                 "matching_visual_group": first.reference(), "independent_matches": independent_matches})
                inferred_counts[record.match][category_name] += 1
                added += 1
        summaries.append({"reference": first.reference(), "width": width, "height": height, "rarity": rarity,
                          "observed_count": len(cluster), "matches": dict(matches),
                          "clue_supported_category": category_name,
                          "category_signal_conflict": len(labels) > 1,
                          "direct_category_labels": sum(bool(record.item.get("category")) for record in cluster),
                          "direct_category_recordings": len(prior_by_match), "additional_category_inferences": added,
                          "catalog_price_candidates": len(prices),
                          "catalog_price_range": [min(prices), max(prices)] if prices else None,
                          "examples": [record.reference() for record in cluster[:5]]})
    summaries.sort(key=lambda row: (-row["observed_count"], row["reference"]["match"],
                                    row["reference"]["row"], row["reference"]["column"]))
    return {"similarity_threshold": similarity, "observed_items": sum(map(len, groups)),
            "appearance_groups": len(groups), "across_multiple_matches": sum(len(row["matches"]) > 1 for row in summaries),
            "known_categories_supported_by_clues": sum(bool(row["clue_supported_category"]) for row in summaries),
            "conflicting_groups": sum(row["category_signal_conflict"] for row in summaries),
            "later_clue_labels_equal_to_earlier_same_appearance": forward_matches,
            "later_clue_labels_conflicting_with_earlier_same_appearance": forward_conflicts,
            "later_category_checks_using_two_earlier_recordings": dict(later_checks),
            "inferred_categories_by_match": {match: dict(counts) for match, counts in inferred_counts.items()},
            "additional_category_inferences": len(inferred), "category_inference_evidence": inferred,
            "groups": summaries}


def reveal_video_frames(trial: dict, folder: Path, reference: np.ndarray) -> list[np.ndarray]:
    recording = trial.get("video")
    source = folder / "events.jsonl"
    if not recording or not Path(recording).is_file():
        return []
    index = trial.get("after_video_frame")
    if type(index) is not int and trial.get("after_frame") and source.is_file():
        with source.open(encoding="utf-8") as stream:
            event = next((row for line in stream if line.endswith("\n")
                          and (row := json.loads(line)).get("image") == trial["after_frame"]), {})
        index = event.get("video_frame")
    capture = cv2.VideoCapture(recording)
    result = []
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            return result
        if type(index) is not int:
            seconds = trial.get("video_seconds")
            if type(seconds) not in (int, float):
                return result
            center, window = round(seconds*fps), round(fps)
            first = max(0, center-window)
            if not capture.set(cv2.CAP_PROP_POS_FRAMES, first):
                return result
            nearest = 6.0
            for candidate in range(first, center+window+1):
                ok, frame = capture.read()
                if not ok:
                    break
                if frame.shape != reference.shape or not same_final_header(reference, frame):
                    continue
                distance = float(cv2.absdiff(reference[BOARD_IMAGE], frame[BOARD_IMAGE]).mean())
                if distance < nearest:
                    index, nearest = candidate, distance
        if type(index) is not int or not capture.set(cv2.CAP_PROP_POS_FRAMES, index):
            return result
        cards = np.s_[155:581, 890:1210]
        step = max(1, round(.25*fps))
        for offset in range(8*step+1):
            ok, frame = capture.read()
            if not ok or frame.shape != reference.shape or not same_final_header(reference, frame):
                break
            if (cv2.absdiff(reference[cards], frame[cards]).max(axis=2) > 45).mean() >= .04:
                break
            if offset and offset % step == 0:
                result.append(frame)
    finally:
        capture.release()
    return result


def reveal_still(folder: Path, path: str | None, video: str | None, index: int | None) -> np.ndarray | None:
    if path and (still := folder / path).is_file():
        return cv2.imdecode(np.fromfile(still, np.uint8), cv2.IMREAD_COLOR)
    if not video or not Path(video).is_file() or type(index) is not int:
        return None
    capture = cv2.VideoCapture(video)
    try:
        if capture.set(cv2.CAP_PROP_POS_FRAMES, index):
            ok, frame = capture.read()
            if ok:
                return frame
        return None
    finally:
        capture.release()


def recorded_auction_artwork_frames(folder: Path, recording: str | None):
    if recording and not Path(recording).is_file():
        recording = None
    capture = cv2.VideoCapture()
    opened = False
    try:
        with (folder/"events.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                event = json.loads(line)
                if event["phase"] == "最终拍卖":
                    break
                if "item_artwork" not in event or event.get("model_clue") or "tab" in event:
                    continue
                if not event["item_artwork"]:
                    yield event, None
                    continue
                frame = None
                if event.get("image") and (picture := folder/event["image"]).is_file():
                    frame = cv2.imdecode(np.fromfile(picture, np.uint8), cv2.IMREAD_COLOR)
                elif recording and type(index := event.get("video_frame")) is int:
                    if not opened and not capture.isOpened():
                        opened = True
                        capture.open(recording)
                    if capture.isOpened() and capture.set(cv2.CAP_PROP_POS_FRAMES, index):
                        ok, decoded = capture.read()
                        if ok and capture.get(cv2.CAP_PROP_POS_FRAMES) == index+1:
                            frame = decoded
                if frame is not None and frame.shape[:2] == (720, 1280):
                    yield event, frame
    finally:
        capture.release()


def compare_artwork_templates(audits: list[dict], candidates: dict[str, Path], *, category_consensus=False,
                              unread_seconds: float = 0., supplement=False) -> dict:
    indices = {key:load_artwork_templates(path) for key,path in candidates.items()}
    if category_consensus:
        indices.update({f"{key}·同品类复核":load_artwork_templates(path, category_consensus=True)
                        for key,path in candidates.items()})
    if supplement:
        indices["现用加补充"] = ArtworkFallback(indices["现用·同品类复核"], indices["候选·同品类复核"])
    modes = {name: (index, 0.) for name, index in indices.items()}
    if unread_seconds:
        modes.update({f"{name}·跨跳帧": (index, unread_seconds) for name, index in indices.items()})
    catalog = read_catalog(CATALOG_PATH)
    results = {name:Counter() for name in modes}
    results_by_room = {name:defaultdict(Counter) for name in modes}
    samples = defaultdict(list)
    processed = 0
    frames = 0
    for audit in audits:
        _, prices, _ = archive_slot_prices(audit)
        for match in audit["matches"]:
            source = Path(match["source_frame"]).parent
            if not (source/"events.jsonl").is_file() or not (source/"summary.json").is_file():
                continue
            summary = json.loads((source/"summary.json").read_text(encoding="utf-8"))
            states = {name:SimpleNamespace(artwork_index=index, artwork_pending={}, artwork_matches={},
                                           artwork_catalog=catalog) for name,(index, _) in modes.items()}
            seen = False
            for event, frame in recorded_auction_artwork_frames(source, summary.get("recording")):
                frames += frame is not None
                seen |= frame is not None
                for name, collector in states.items():
                    Trace.record_artwork(collector, event["seconds"], event, frame, unread_seconds=modes[name][1])
            if not seen:
                continue
            processed += 1
            room = summary.get("room") or "大众场"
            settlement = {settlement_item_position(item):item for item in match["items"]}
            for name, collector in states.items():
                for position, recognized in collector.artwork_matches.items():
                    result = settlement.get(position)
                    category = recognized.get("category")
                    price = recognized.get("price_from_settlements")
                    expected_category = (result or {}).get("category")
                    expected_price = prices.get(match["match"], {}).get(position)
                    checks = Counter({"识别出的藏品":1, f"{recognized['rarity']}品质识别":1})
                    if result is None or result.get("rarity") not in (None, recognized["rarity"]):
                        checks["形态或品质冲突"] += 1
                    if category and expected_category:
                        checks["品类独立吻合" if category == expected_category else "品类冲突"] += 1
                    if price is not None:
                        if not expected_price:
                            checks["单价待独立核实"] += 1
                        elif price not in expected_price:
                            checks["单价冲突"] += 1
                        elif len(expected_price) == 1:
                            checks["单价独立吻合"] += 1
                        else:
                            checks["单价属于结算候选"] += 1
                    results[name].update(checks)
                    results_by_room[name][room].update(checks)
                    samples[name].append({"对局":f"{audit['data_folder']}/{match['match']}", "位置":position,
                                          "识别":recognized, "结算品类":expected_category,
                                          "独立单价候选":sorted(expected_price) if expected_price else None,
                                          "核对":dict(checks)})
    return {"留出有合格图案画面的局数":processed, "实际可回读图案画面数":frames,
            "汇总":results, "分场":results_by_room, "逐件":samples}


def verify_complete_reveals(audit: dict) -> dict:
    results = []
    for trial in (*audit["trials"], *audit.get("public_comparisons", [])):
        if "完整信息" not in trial.get("clue", {}).get("reveals", ()):
            continue
        public = trial["source"] == "公共线索"
        if public and not trial.get("after_frame") and trial.get("after_video_frame") is None:
            trial = {**trial, "after_frame": trial.get("first_frame"), "after_video_frame": trial.get("first_video_frame"),
                     "video_seconds": trial.get("first_seen_seconds")}
        row = {key: trial.get(key) for key in ("match", "round", "slot", "clue", "video", "video_seconds",
                                                "before_frame", "after_frame", "before_video_frame", "after_video_frame",
                                                "settlement_frame", "source")}
        if not trial.get("evidence_folder") or not trial.get("settlement_frame"):
            results.append({**row, "status": "缺少实测图片"})
            continue
        folder = Path(trial["evidence_folder"])
        before, after = (reveal_still(folder, trial.get(f"{side}_frame"), trial.get("video"),
                                     trial.get(f"{side}_video_frame")) for side in ("before", "after"))
        settlement_path = Path(trial["settlement_frame"])
        if before is None or after is None or not settlement_path.is_file():
            results.append({**row, "status": "缺少实测图片"})
            continue
        settlement = cv2.imdecode(np.fromfile(settlement_path, np.uint8), cv2.IMREAD_COLOR)
        if any(frame is None or frame.shape[:2] != (720, 1280) for frame in (before, after, settlement)):
            results.append({**row, "status": "图片尺寸不可核实"})
            continue
        if not public and not same_final_header(before, after):
            results.append({**row, "status": "选购前后已切换阶段"})
            continue
        views = [after, *reveal_video_frames(trial, folder, after)]
        rect_fields = ("top", "left", "width", "height")
        artwork_positions = []
        for frame in views:
            cells, links = board(frame)
            artwork = board_artwork(frame, {"cells": cells, "outline_links": links})
            artwork_positions.append({tuple(item[field] for field in rect_fields) for item in artwork})
        settled_views = [settlement, *settlement_video_frames(settlement_path, settlement)]
        found, unverified = [], []
        for item in settlement_layout(settlement)["items"]:
            position = tuple(item[field] for field in rect_fields)
            references = [feature for frame in settled_views if (feature := item_feature(frame, item)) is not None]
            old = auction_item_feature(before, item)
            if not references:
                continue
            old_score = max(float(old @ ref) for ref in references) if old is not None else 0.0
            features = [auction_item_feature(frame, item) for frame in views]
            raw_scores = [max(float(feature @ ref) for ref in references) if feature is not None else 0.0
                          for feature in features]
            scores = [score if position in locations else 0.0
                      for score, locations in zip(raw_scores, artwork_positions, strict=True)]
            supporting = sum(score >= .68 and score-old_score >= .30 for score in scores)
            if max(scores) < .73 or not supporting:
                if max(raw_scores) >= .73 and max(raw_scores)-old_score >= .30:
                    unverified.append({**item, "像素最高相似度": round(max(raw_scores), 3)})
                continue
            found.append({**item, "选购前相似度": round(old_score, 3), "选购后最高相似度": round(max(scores), 3),
                          "复核画面数": supporting})
        expected = trial["clue"]["random_items"]
        verified = sum(item["复核画面数"] >= 2 for item in found)
        if expected and len(found) > expected:
            status = "检测数超过线索说明"
        elif verified and (expected is None or verified == expected):
            status = "连续画面对上结算藏品图案"
        elif found:
            status = "部分图案有对照证据"
        elif unverified:
            status = "像素相似，盘面图案待核对"
        else:
            status = "缺少可匹配图案"
        results.append({**row, "status": status, "实测画面数": len(views), "对应图案": found,
                        "仅像素相似的候选": unverified})
    return {"状态计数": dict(Counter(row["status"] for row in results)), "对照": results}


def main() -> int:
    parser = argparse.ArgumentParser(description="按结算截图中的藏品外观统计重复出现次数")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--audit", type=Path)
    mode.add_argument("--complete-reveals", type=Path, help="用线索复核报告对照完整信息图案与最终结算")
    mode.add_argument("--template-records", type=Path, help="从已结算的录像导出 CPU 藏品图案模板")
    mode.add_argument("--compare-templates", type=Path, help="用时间上独立的多批结算录像核对两套模板")
    parser.add_argument("--candidate-template", type=Path, help="要复核的新版图案模板")
    parser.add_argument("--category-consensus", action="store_true", help="额外复核允许同品类图案模板互为旁证的模式")
    parser.add_argument("--unread-seconds", type=float, default=0., help="额外复核动画暂时读不到图案后再确认的时间窗口")
    parser.add_argument("--supplement", action="store_true", help="额外复核先查现用模板、再查候选模板")
    mode.add_argument("--prices-audit", type=Path, help="利用图鉴、结算总价和重复图案反推候选价格")
    parser.add_argument("--price-training-through", type=int, help="仅用此局及之前的录像拟合价格，之后的用于验证")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if not 0 <= args.unread_seconds <= 5 or args.unread_seconds and not args.compare_templates:
        parser.error("图案复核窗口需在0到5秒之间，且只能用于模板对照")
    if args.supplement and not (args.compare_templates and args.category_consensus):
        parser.error("补充模板需要同时复核现用与候选的同品类模式")
    if args.compare_templates:
        if not args.candidate_template:
            parser.error("模板对照须指定候选模板")
        holds = json.loads(args.compare_templates.read_text(encoding="utf-8"))
        report = compare_artwork_templates(holds, {"现用":ARTWORK_TEMPLATES, "候选":args.candidate_template},
                                           category_consensus=args.category_consensus, unread_seconds=args.unread_seconds,
                                           supplement=args.supplement)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        print(json.dumps({key:value for key,value in report.items() if key != "逐件"}, ensure_ascii=False))
        return 0
    if args.prices_audit:
        data = json.loads(args.prices_audit.read_text(encoding="utf-8"))
        report = report_item_prices(data, training_through=args.price_training_through)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        print(json.dumps({key: value for key, value in report.items() if key not in ("groups", "heldout")},
                         ensure_ascii=False))
        return 0
    if args.template_records:
        data = audit_settlements(args.template_records)
        if args.price_training_through is not None:
            data["matches"] = [row for row in data["matches"]
                               if match_order(row["match"])[0] <= args.price_training_through]
        _, prices, _ = archive_slot_prices(data)
        templates = artwork_templates(group_appearances(read_appearances(data)), prices)
        if not templates:
            parser.error("采集目录没有可用的藏品模板")
        save_artwork_templates(args.output, templates)
        print(json.dumps({"模板组数": len(templates), "有品类依据的模板组数": sum(bool(group.category) for group in templates),
                          "有独立价格依据的模板组数": sum(group.settlement_price is not None for group in templates)},
                         ensure_ascii=False))
        return 0
    if args.complete_reveals:
        data = json.loads(args.complete_reveals.read_text(encoding="utf-8"))
        report = verify_complete_reveals(data)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        print(json.dumps(report["状态计数"], ensure_ascii=False))
        return 0
    data = json.loads(args.audit.read_text(encoding="utf-8"))
    similarity = .97
    items = read_appearances(data)
    groups = group_appearances(items, similarity)
    report = report_appearances(groups, similarity, read_catalog(CATALOG_PATH))
    report["single_frame_groups"] = len(group_appearances(items, similarity, use_video=False))
    report["minimum_similarity_to_revealed_screenshot"] = .80
    report["items_with_aligned_video_frames"] = sum(len(item.features) > 1 for item in items)
    report["items_with_visible_appearance_change_across_frames"] = sum(
        any(float(item.features[0] @ candidate) < .94 for candidate in item.features[1:]) for item in items
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in
                      ("groups", "category_inference_evidence", "inferred_categories_by_match")}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
