"""Replay the final-bid model on recordings without sending game inputs."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from math import ceil
import json
from pathlib import Path

import torch

from mumu_auction_rl import ACTIONS as LIVE_ACTIONS, shadow_quote
from mumu_auction_sim import DEFAULT_OPENING
from mumu_bid_windows import ExecutionWindows, clue_bid_slot
from mumu_box_value import CATALOG_PATH, match_order, price_shapes, read_catalog
from mumu_clue_sim import BoardClueMemory, ClueAnswer, ClueRule, RecordedClues, SeenItem, public_clue_reads
from mumu_final_advantage import QUOTES, advantage_predictor, load_networks
from mumu_generic_selfplay import ACTIONS, FINAL, FINAL_OFFSETS, PASS, PHASES, RUSH, STEP, Encoder, Event, View
from mumu_live_batch import read_journal, saved_summary
from mumu_market_replay import observed_window, ranked_amounts


PHASE_INDEX = {name:index for index,name in enumerate(PHASES)}
PHASE_INDEX['最终拍卖'] = 3
SEATS = {f"{index+1}P":index for index in range(4)}


def confirmed_receipt(trial: dict) -> ClueAnswer | None:
    clue = trial.get("visible_result") or {}
    rule = ClueRule.read(clue)
    cells: dict[tuple[int, int], dict] = {}
    if trial.get("evidence") in ("同阶段连续画面", "同阶段部分验证"):
        declared = ClueRule.read(trial.get("clue") or {}) or rule
        for key, label, effect_ in (("new_rarity_labels", "rarity", "品质"), ("new_category_icons", "category_icon", "品类")):
            if declared is None or effect_ in declared.reveals:
                for item in trial.get(key, ()):
                    cells.setdefault((item["row"], item["column"]), {})[label] = item[label]
        if declared is None or "轮廓" in declared.reveals:
            for box in trial.get("new_shape_boxes", ()):
                cells.setdefault((box["top"], box["left"]), {})["shape"] = (box["width"], box["height"])
    items = tuple(SeenItem(anchor, item.get("shape"), item.get("rarity"), item.get("category_icon"))
                  for anchor, item in cells.items())
    value = clue.get("value")
    metric = rule.metric if rule is not None and value is not None else None
    if metric is None and not items:
        return None
    return ClueAnswer(items, metric, value if metric is not None else None, rule.scope if rule else None)


class VisibleMatch:
    def __init__(self, *, opening: int = DEFAULT_OPENING, bid_step: int = STEP,
                 bid_offsets: tuple[int, ...] = FINAL_OFFSETS, role: str = "通用角色"):
        self.round = 1
        self.phase = 0
        self.opening = opening
        self.bid_step = bid_step
        self.bid_offsets = bid_offsets
        self.role = role
        self.live_highest = 0
        self.last_amounts = dict.fromkeys(SEATS, 0)
        self.clue_bids: dict[tuple[int, int, str], int] = {}
        self.seen_receipts: set[tuple[int, int, int]] = set()
        self.rushes: set[int] = set()
        self.public_actions: list[Event] = []
        self.own_actions: list[Event] = []
        self.private_clues: list[ClueAnswer] = []
        self.public_numbers = RecordedClues()
        self.public_clue_frames: list[dict] = []
        self.board_memory = BoardClueMemory()
        self.latest_board = {}

    def remember(self, record: Event, *, public: bool = True) -> None:
        if public:
            self.public_actions.append(record)
        if record.seat == 0:
            self.own_actions.append(record)

    def observe_public_clues(self, row: dict, phase: int) -> None:
        if self.phase == 1 and phase != 1:
            for reading in public_clue_reads(self.public_clue_frames):
                for capture, clue in reading.samples:
                    self.public_numbers.observe({**capture, "clues":[{"clue":clue}]})
            self.public_clue_frames.clear()
        if phase == 0 and self.phase != 0:
            self.public_clue_frames.clear()
        if phase in (0, 1) and row.get("clues"):
            capture = {key:row[key] for key in ("phase", "round", "clues", "seconds", "video_frame", "capture_ns") if key in row}
            if type(capture.get("seconds")) not in (int, float):
                if type(stamp := capture.get("capture_ns")) is not int:
                    return
                capture["seconds"] = stamp / 1_000_000_000
            self.public_clue_frames.append(capture)

    def observe(self, row: dict) -> None:
        if "tab" in row:
            return
        phase = PHASE_INDEX.get(row.get("phase"))
        if type(row.get("round")) is int and 1 <= row["round"] <= 4:
            self.round = row["round"]
        if row.get("phase") == "抢拍阶段":
            seat, price = row.get("rush_visible_seat"), row.get("rush_fee_displayed")
            if self.round not in self.rushes and seat in SEATS and type(price) is int and price > 0:
                self.remember(Event(self.round, self.phase, SEATS[seat],RUSH,price))
                self.rushes.add(self.round)
        if (award := row.get("auction_award")) and award.get("evidence") == "数值回执":
            turn, slot = award.get("round"), award.get("slot")
            key = 2, turn, slot
            if turn in (1, 2, 3, 4) and slot in (1, 2, 3) and key not in self.seen_receipts:
                if receipt := confirmed_receipt(award):
                    self.seen_receipts.add(key)
                    self.private_clues.append(receipt)
        if phase is None:
            return
        self.observe_public_clues(row, phase)
        self.phase = phase
        if "cells" in row:
            self.latest_board = row
            self.board_memory.observe(row)
        if phase == 0 and (trial := row.get("experiment")):
            slot = trial.get("slot")
            key = phase, self.round, slot
            if slot in (1, 2, 3) and key not in self.seen_receipts:
                self.seen_receipts.add(key)
                self.remember(Event(self.round,phase,0,slot,trial.get("price", 0)),public=False)
                if receipt := confirmed_receipt(trial):
                    self.private_clues.append(receipt)
        if phase == 2:
            for card in row.get("clues", ()):
                slot = clue_bid_slot(row, card.get("slot"))
                if slot not in (1, 2, 3):
                    continue
                for bid in card.get("visible_bids", ()):
                    seat, amount = bid.get("seat"), bid.get("amount")
                    key = self.round, slot, seat
                    if seat in SEATS and type(amount) is int and amount > self.clue_bids.get(key, 0):
                        self.clue_bids[key] = amount
                        self.remember(Event(self.round, phase, SEATS[seat], 3+slot, amount))
        if phase != 3:
            return
        ranks = ranked_amounts(row.get("leaderboard", []))
        panel = row.get("my_bid_panel") or {}
        if ranks is None or panel.get("highest") != max(ranks.values()) or any(
                value < self.last_amounts[seat] for seat,value in ranks.items()):
            return
        for seat,price in sorted(ranks.items(),key=lambda entry:entry[1]):
            if price > self.last_amounts[seat]:
                offset = price-self.live_highest-self.bid_step if self.live_highest else 0
                action = FINAL+self.bid_offsets.index(offset) if offset in self.bid_offsets else FINAL
                self.remember(Event(self.round,phase,SEATS[seat],action,price))
                self.live_highest = max(self.live_highest, price)
        self.last_amounts = ranks

    def view(self, row: dict, note: dict, quote, catalog: dict) -> View:
        legal = {PASS:0, **{action:quote.minimum+self.bid_offsets[action-FINAL]
                           for action in (FINAL,FINAL+1,FINAL+2) if action-FINAL+1 in quote.legal()}}
        return self.priced_view(row, catalog, quote.estimate, note.get("clue_weight") or 0,
                                quote.wallet-quote.fees, quote.fees, quote.remaining, legal)

    def priced_view(self, row: dict, catalog: dict, estimate: float, evidence: float, cash: int,
                    spent: int, attempts: int, legal: dict[int, int], *, cards=(),
                    remembered_outlines: BoardClueMemory | None = None) -> View:
        visible = price_shapes(self.latest_board, catalog)
        board = tuple(SeenItem((item["top"],item["left"]),(item["width"],item["height"]),
                              item["rarity"],item["category"])
                      for item in visible if item["candidates"])
        if remembered_outlines is not None:
            current = {remembered_outlines.rectangle(item) for item in visible}
            missing = remembered_outlines.missing_shapes(current, catalog, purchase_round=self.round)
            board += tuple(SeenItem(rect[:2], rect[2:]) for rect in missing)
        rank = max(self.last_amounts,key=self.last_amounts.__getitem__)
        leader = SEATS[rank] if self.last_amounts[rank] else None
        public = tuple(ClueAnswer(metric=metric,number=value,scope=scope)
                       for scope,metric,value in self.public_numbers.confirmed_numbers())
        phase = PHASE_INDEX.get(row.get("phase"), 3)
        return View(0,phase,self.round,min(24,ceil(row["timer"]*24/30)),estimate,evidence,
                    cash,spent,attempts,leader,board,public,tuple(self.private_clues),
                    tuple(self.public_actions),tuple(self.own_actions),cards,legal,
                    free_left=max(0,3-sum(action.phase == 0 and action.price == 0 for action in self.own_actions))
                    if self.role == "佩洛伊斯" else 0, opening_price=self.opening, role=self.role,
                    timer_seconds=row["timer"] if phase == 3 else None)


def recommendation(events: list[dict], catalog: dict, predict, minimum_gain: int) -> dict:
    match = VisibleMatch()
    for index,row in enumerate(events):
        match.observe(row)
        note = row.get("model_bid") or {}
        if row.get("phase") != "最终拍卖" or note.get("status") != "模型出价建议" or note.get("bid_number") == 2:
            continue
        if (type(row.get("timer")) is not int or not 0 < row["timer"] <= 30
                or type(note.get("estimate")) is not int or note.get("action") not in LIVE_ACTIONS):
            continue
        quote = shadow_quote(row, note["estimate"])
        if quote is None or quote.remaining != 5:
            continue
        live_action = QUOTES[LIVE_ACTIONS.index(note["action"])]
        view = match.view(row,note,quote,catalog)
        if live_action not in view.legal_prices:
            continue
        candidates = tuple(a for a in view.legal_prices if a in (PASS,FINAL,live_action))

        def prefer(case):
            scores = predict(case,live_action).min(axis=0)
            winner = max((live_action,*candidates),key=lambda action:scores[QUOTES.index(action)])
            gain = scores[QUOTES.index(winner)]
            return (winner,round(float(gain))) if gain > minimum_gain else (live_action,0)

        alternative, gain = prefer(view)
        clock = replace(view,turns_left=min(24,row["timer"]))
        clock_check, clock_gain = prefer(clock)
        remembered = match.board_memory.items(match.latest_board,catalog)
        memory_check, memory_gain = prefer(replace(view,board=remembered))
        combined_check, combined_gain = prefer(replace(clock,board=remembered))
        recommendation = {"time":row["seconds"],"frame":row.get("image"),"video_frame":row.get("video_frame"),
                          "timer":row["timer"],"live_action":ACTIONS[live_action],"candidate":ACTIONS[alternative],
                          "clock_check":ACTIONS[clock_check],"board_memory_check":ACTIONS[memory_check],
                          "combined_check":ACTIONS[combined_check],"visible_candidate_gain":gain,
                          "current_top":row["my_bid_panel"]["highest"],
                          "current_amount":row["my_bid_panel"]["amount"],"visible_shapes":len(view.board),
                          "shapes_with_memory":len(remembered),
                          "known_public_numbers":len(view.public_clues),"previous_visible_actions":len(view.public_actions)}
        if clock_check != alternative or combined_check != memory_check:
            return {**recommendation,"status":"两种时钟换算建议不一致"}
        if memory_check != alternative:
            return {**recommendation,"status":"当前盘面与已确认的早先轮廓建议不一致"}
        recommendation["conservative_gain"] = min(gain,clock_gain,memory_gain,combined_gain)
        if alternative == live_action:
            return {**recommendation,"status":"沿用实盘动作"}
        if alternative == PASS:
            return {**recommendation,"status":"建议等待"}
        target = view.legal_prices[alternative]
        panel = row["my_bid_panel"]
        amount = panel.get("amount")
        if type(amount) is not int or target < amount or (target-amount) % STEP:
            return {**recommendation,"target":target,"status":"金额按钮无法安全到达"}
        increments = (target-amount)//STEP
        if not (panel.get("raise_enabled") if increments else panel.get("confirm_enabled")):
            return {**recommendation,"target":target,"status":"可用按钮证据不足"}
        timing = ExecutionWindows((),())
        needed = timing.required_time(increments,jump=bool(panel.get("jump_enabled")))
        window = observed_window(events,index,needed)
        own_tap = any(inside.get("action") == "已点出价按钮" and row["seconds"] <= inside["seconds"] < row["seconds"]+needed
                      for inside in events[index+1:] if inside.get("phase") == "最终拍卖")
        return {**recommendation,"target":target,"window":window,
                "status":"原实盘已操作，后续时间需另证" if own_tap else window["status"]}
    return {"status":"缺少完整首笔报价输入"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--from-round", type=int, default=144)
    parser.add_argument("--through-round", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.from_round < 1 or (args.through_round is not None and args.through_round < args.from_round):
        parser.error("旁路回放局号范围无效")
    torch.set_num_threads(1)
    catalog = read_catalog(CATALOG_PATH)
    categories = tuple(sorted({item.category for items in catalog.values() for item in items}))
    encoder = Encoder(categories)
    networks = load_networks(args.model,encoder)
    if networks[0][2].out_features != 2*len(QUOTES):
        raise ValueError("旁路回放需要有两类续拍预测的抗跟价模型")
    predict = advantage_predictor(encoder,networks)
    model = torch.load(args.model,map_location="cpu",weights_only=True)
    if type(model.get("minimum_gain")) is not int:
        raise ValueError("训练时选择了规则基线，当前没有要旁路观察的阈值")
    results = []
    completed = {entry["folder"]:entry for entry in read_journal(args.data/"batch.jsonl") if entry["event"]=="完成一局"}
    if not completed:
        raise ValueError("旁路回放需要已结算的实盘账本")
    oversized = []
    sensitivity = {threshold:Counter() for threshold in (1_000,4_000) if threshold != model["minimum_gain"]}
    for folder, entry in sorted(completed.items(),key=lambda item:match_order(item[0])):
        if args.through_round is not None and entry["count"] > args.through_round:
            continue
        summary = saved_summary(args.data/folder)
        ranking = ranked_amounts(summary.get("last_visible_final_ranking", []))
        opponent_max = max((price for seat,price in (ranking or {}).items() if seat!="1P"),default=0)
        if opponent_max > 600_000:
            oversized.append({"match":folder,"top_opponent_bid":opponent_max})
        if entry["count"] < args.from_round:
            continue
        events = read_journal(args.data/folder/"events.jsonl")
        row = recommendation(events,catalog,predict,model["minimum_gain"])
        for threshold,counts in sensitivity.items():
            counts[recommendation(events,catalog,predict,threshold)["status"]] += 1
        receipt = next((note["target"] for event in events if (note:=event.get("model_bid") or {}).get("status")
                        == "出价回执已确认" and note.get("bid_number")==1 and type(note.get("target")) is int),None)
        settlement = entry.get("settlement") or {}
        results.append({"match":folder,**row,"actual_first_receipt":receipt,
                        "observed_opponent_max":opponent_max if ranking is not None else None,
                        "actual_match_net":settlement.get("my_delta")})
    report = {"来源":"录制画面识别事件，只回放首笔","起始局号":args.from_round,"最后局号":args.through_round,
              "模型阈值":model["minimum_gain"],
              "模型文件指纹":sha256(args.model.read_bytes()).hexdigest(), "超过模拟常规初始资金的对手报价":oversized,
              "局数":len(results),"状态":dict(Counter(row["status"] for row in results)),"对局":results,
              "改价阈值敏感性":{threshold:dict(counts) for threshold,counts in sensitivity.items()},
              "限制":["按两种比例将显示秒数换算为模拟剩余操作轮数，建议须一致",
                       "用早先反复识别的轮廓核对对当前画面的建议，两者须一致",
                       "只采用该时点以前可见的信息，后续画面只检查按钮和时间",
                       "可见对手动作没有覆盖同一帧内的所有报价，实际收益和对手反应仍未知"]}
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k!="对局"},ensure_ascii=False),flush=True)


if __name__ == "__main__":
    main()
