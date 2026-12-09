"""Separate Royal final-auction price, decision, and execution limits from traces."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import fmean, median

from mumu_elite_match_review import bid_execution, save, verified_rival_final_bid
from mumu_live_batch import read_journal, saved_summary
from mumu_live_policy import UI_TIMING, enough_bid_time, rescale_forecast, worst_decile
from mumu_market_replay import observed_window, ranked_amounts, recorded_final_controls


RISK_WAIT = {"首笔中标亏损概率过高，等待", "跟价亏损概率过高，等待", "终拍尾部亏损超限，等待"}
RACE_LOSS = {"预填后对手抢先报价", "确认后对手抢先报价", "出价过低被拒绝"}


def quote_route(event, target, terms):
    panel = event["my_bid_panel"]
    shown, clock = panel.get("amount"), event["timer"]
    if type(shown) is not int:
        return {"路径":"当前金额不可读"}
    if shown > target:
        return {"路径":"当前金额高于最低合法价"}
    if shown == target:
        if panel.get("confirm_label") != "确认出价" or panel.get("confirm_enabled") is not True:
            return {"路径":"确认按钮未亮"}
        return {"路径":"直接确认", "调价次数":0, "所需秒":UI_TIMING.required_time(0, jump=False)}
    step = terms["step"]
    if (target-shown) % step or (shown and (shown < terms["opening"] or (shown-terms["opening"]) % step)):
        return {"路径":"当前金额没有合法调价路径"}
    jump = terms.get("jump")
    can_jump = (type(jump) is int and jump > 0 and jump % step == 0 and panel.get("jump_enabled") is True
                and event.get("bid_increments", {}).get("large") == jump)
    jumps, remaining = divmod(target-shown, jump) if can_jump else (0, target-shown)
    raises, remainder = divmod(remaining,step)
    if remainder or (raises and panel.get("raise_enabled") is not True):
        return {"路径":"调价按钮证据不足"}
    taps = jumps+raises
    return {"路径":"调价再确认", "调价次数":taps, "所需秒":round(UI_TIMING.required_time(taps,jump=False),2),
            "现场倒计时足够调价":enough_bid_time(clock,taps,jump=False)}


def evaluated_frames(events, terms, highest, entry, wallet_net):
    target = highest+terms["step"] if highest else terms["opening"]
    for index, event in enumerate(events):
        clock, spent, account = event.get("timer"), event.get("this_round_spent"), event.get("wallet")
        panel = event.get("my_bid_panel") or {}
        if (event.get("phase") != "最终拍卖" or any(type(v) is not int for v in (clock, spent, account))
                or not 1 <= clock <= 10 or min(spent,account) < 0 or panel.get("highest") != highest
                or event.get("bid_increments", {}).get("small") != terms["step"]):
            continue
        ranks = ranked_amounts(event.get("leaderboard", ()))
        if not ranks or max(ranks.values()) != highest or ranks["1P"] > 0 and ranks["1P"] >= highest:
            continue
        attempts = panel.get("attempts_left")
        data = {"时点":event["seconds"], "画面":event.get("image"), "录像帧":event.get("video_frame"),
                "倒计时":clock, "当时余额":account, "当时已花线索与抢拍":spent, "已报价":ranks["1P"],
                "全成本":target+entry+spent, "若成交胜过实盘所需箱价":target+entry+spent+wallet_net,
                "剩余报价次数":attempts, "报价":target}
        if type(attempts) is not int or attempts < 1 or account < target:
            yield {**data,"路径":"余额不足" if account < target else "未确认有报价次数"}
            continue
        route = quote_route(event,target,terms)
        if (needed := route.get("所需秒")) is not None:
            route["窗口"] = observed_window(events,index,needed,max_sample_gap=UI_TIMING.incremental_seconds)
        yield {**data,**route}


def missed_quote(result, start, summary, events):
    settlement, terms = result["settlement"], summary.get("final_bid_terms") or {}
    standings = summary.get("last_visible_final_ranking") or ()
    rival = verified_rival_final_bid(standings,settlement,terms)
    truth, net = settlement.get("box_value"), result.get("observed_wallet_delta")
    detail = {"结算箱价":truth, "实际净额":net, "本人中标":settlement.get("own_won"), "实录他席末价":rival,
              "阶段报价上限":(start.get("royal_rollout") or {}).get("cap")}
    executions = bid_execution(events)
    detail["控制结果"] = dict(Counter(e["状态"] for e in executions.values()))
    if (settlement.get("own_won") is not False or type(truth) is not int or type(net) is not int or rival is None
            or summary.get("recording_continuation") or result.get("recovery_folder")):
        return {**detail,"结论":"本人中标" if settlement.get("own_won") is True else "缺完整报价链或未单独核实对手末价"}
    opening, step = terms["opening"], terms["step"]
    entry = (start.get("lobby_bankroll") or {}).get("shown_entry_fee",start.get("profit_entry_fee"))
    if type(entry) is not int or entry < 0:
        return {**detail,"结论":"缺少实盘入场费核实"}
    target = rival+step if rival else opening
    frames = list(evaluated_frames(events,terms,rival,entry,net))
    detail.update(目标报价=target, 有效画面数=len(frames))
    if not frames:
        return {**detail,"结论":"最后十秒未核实对手末价下的可读报价画面"}
    first, last = frames[0], frames[-1]
    detail.update(首次核实=first, 最晚核实=last,
                  若按该价直接中标净额=truth-last["全成本"], 相对实盘条件净额=truth-last["若成交胜过实盘所需箱价"])
    if detail["相对实盘条件净额"] <= 0:
        return {**detail,"结论":"超过实录末价一档即使中标也未超过实盘净收益"}
    notes = [row["model_bid"] for row in events if row.get("phase") == "最终拍卖" and
             (row.get("model_bid") or {}).get("target") == target]
    statuses = {note["status"] for note in notes}
    detail["同档模型状态"] = sorted(statuses)
    enough = [frame for frame in frames if frame.get("窗口", {}).get("status") == "可见时间充足"
              and (frame["路径"] == "直接确认" or frame["现场倒计时足够调价"])]
    detail["可见时间足够的路径数"] = dict(Counter(frame["路径"] for frame in enough))
    if enough:
        detail["最早时间足够画面"] = enough[0]
        direct = next((frame for frame in enough if frame["路径"] == "直接确认"),None)
        if direct:
            detail["可直接确认画面"] = direct
    cap = detail["阶段报价上限"]
    same_route = [execution["状态"] for (_,price),execution in executions.items() if price == target]
    if "达到场次阶段报价上限" in statuses or type(cap) is int and target > cap:
        reason = "超过阶段上限"
    elif all(frame["路径"] == "余额不足" for frame in frames):
        reason = "余额不足"
    elif "按平均净收益出价" in statuses and any(state in RACE_LOSS for state in same_route):
        reason = "决定报此档但抢先或回执受阻"
    elif "按平均净收益出价" in statuses and enough and any(state in ("模型决定出价，未记录点击", "点击前复核拦截") for state in same_route):
        reason = "决定报此档且有可操作窗口，需核对点击"
    elif statuses & RISK_WAIT:
        reason = "模型风控等待"
    elif "按平均净收益等待" in statuses:
        reason = "模型收益比较后等待"
    else:
        reason = "未找到同档可执行窗口" if not enough else "有可见窗口但没有同档决策记录"
    return {**detail,"结论":reason}


def audit(active: Path, first, through, *, lead_prefill=False):
    journal = read_journal(active/"batch.jsonl")
    starts = {row["folder"]:row for row in journal if row["event"] == "开始一局"}
    rows = []
    animation = []
    for row in journal:
        if (row["event"] != "完成一局" or row.get("room") != "富豪场" or row.get("net_source") != "结算页与大厅一致"
                or type(number := (row.get("goal_net") or {}).get("confirmed_rounds")) is not int
                or not first <= number <= through):
            continue
        folder = row["folder"]
        summary = saved_summary(active/folder)
        events = list(recorded_final_controls(read_journal(active/folder/"events.jsonl")))
        start = starts.get(folder, {})
        reviewed = {"局次":number,"对局":folder,**missed_quote(row,start,summary,events)}
        if lead_prefill and not row.get("recovery_folder"):
            reviewed["领先先加一档"] = single_step_lead_review(
                events, summary.get("final_bid_terms") or {}, start.get("royal_rollout") or {}, start.get("profit_entry_fee"))
            animation.extend(observed_increment_delays(events))
        rows.append(reviewed)
    result = {"实盘范围":[first,through], "核对局数":len(rows),
            "口径":"只追溯可核实的实录对手末价，检查最后十秒内高一档时的最低可报价、余额与可见控制。"
                   "调价时间沿用控制脚本的按钮时延。只凭一帧可见还不足以证明有时间操作。"
                   "以实录对手之后不再加价、当时立刻成交作条件对照，不能据此推算真实可获得收益。",
              "时序归因":dict(Counter(row["结论"] for row in rows)), "逐局":rows}
    if lead_prefill:
        planned = [case for row in rows for case in row.get("领先先加一档", ())]
        result["领先先加一档"] = {"合格报价":len(planned),
                                "能少按一次的原位报价时长":dict(Counter(case["倒计时"] for case in planned)),
                                "依据": "原录像的前一笔实际报价已核对。领先和同一已提交报价保留足以完成一档的时间，"
                                        "对手至少有一次已验证报价。补一次报价需通过原风控。验算只涉及按键和时序。"}
        if animation:
            result["从点加价到画面出现准确新金额"] = {
                "样本数":len(animation), "中位秒":median(animation),
                "90百分位秒":sorted(animation)[int(.9 * (len(animation) - 1))], "最大秒":max(animation),
                "依据":"必须实际记录到金额滚动的中间值，并在对手榜单、报价次数都未变化时读到准确的新金额。"}
    return result


def observed_increment_delays(events):
    pending = None
    measured = []
    for event in events:
        if event.get("phase") != "最终拍卖":
            pending = None
            continue
        when = event["seconds"]
        note, panel = event.get("model_bid") or {}, event.get("my_bid_panel") or {}
        ranks = ranked_amounts(event.get("leaderboard", ()))
        if note.get("status") == "已点出价按钮":
            button = note.get("button")
            size = {"小幅加价":"small", "大幅加价":"large"}.get(button)
            delta, old = event.get("bid_increments", {}).get(size), note.get("amount_before")
            quota = panel.get("attempts_left")
            pending = ((when, old, old + delta, ranks, quota, False)
                       if ranks and type(delta) is int and type(old) is int and type(quota) is int else None)
            continue
        if pending is None:
            continue
        start, old, target, original_ranks, quota, rolling = pending
        if when - start > 2 or (ranks and ranks != original_ranks):
            pending = None
        elif when > start and ranks == original_ranks and panel.get("attempts_left") == quota:
            amount = panel.get("amount")
            if type(amount) is int and old < amount < target:
                pending = start, old, target, original_ranks, quota, True
            elif amount == target and rolling:
                measured.append(round(when - start, 2))
                pending = None
    return measured


def single_step_lead_review(events, terms, rollout, entry):
    """Pair a legal advance during our lead with the next observed exact-price decision."""
    step = terms.get("step")
    protection = rollout.get("终拍尾损保护")
    cap = rollout.get("cap")
    if type(step) is not int or step <= 0 or not protection or type(entry) is not int or type(cap) is not int:
        return []
    decisions, cases = {}, []
    leader = eligible_at = preparation = overtaken_at = None
    for event in events:
        if event.get("phase") != "最终拍卖":
            continue
        note = event.get("model_bid") or {}
        status, target = note.get("status"), note.get("target")
        key = note.get("bid_number"), target
        if status == "出价回执已确认":
            # Every receipt starts a new lead and quota. Older cursor states cannot be reused.
            leader = decisions.get(key)
            eligible_at = preparation = overtaken_at = None
        ranks, panel = ranked_amounts(event.get("leaderboard", ())), event.get("my_bid_panel") or {}
        if leader is not None and ranks and panel.get("highest") == max(ranks.values()):
            lead = leader["model_bid"]["target"]
            if ranks["1P"] == lead < panel["highest"] and overtaken_at is None:
                overtaken_at = event["seconds"]
        if (leader is not None and preparation is None and overtaken_at is None and ranks
                and ranks["1P"] == panel.get("highest") == max(ranks.values()) == leader["model_bid"]["target"]):
            amount, attempts = panel.get("amount"), panel.get("attempts_left")
            timer, wallet, spent = (event.get(field) for field in ("timer", "wallet", "this_round_spent"))
            same_state = (event.get("cells"), event.get("outline_links"), event.get("estimate")) == (
                leader.get("cells"), leader.get("outline_links"), leader.get("estimate"))
            if (same_state and type(timer) is int and 2 <= timer <= 10
                    and type(attempts) is int and attempts > 0 and type(spent) is int and type(wallet) is int
                    and amount == ranks["1P"] and panel.get("confirm_label") == "已领先"
                    and panel.get("confirm_enabled") is False and panel.get("raise_enabled") is True
                    and event.get("bid_increments", {}).get("small") == step
                    and any(ranks[seat] > 0 for seat in ("2P", "3P", "4P"))
                    and amount + 2 * step <= min(cap, wallet)):
                if eligible_at is None:
                    eligible_at = event["seconds"]
                elif event["seconds"] > eligible_at:
                    old_note = leader["model_bid"]
                    values = old_note["box_price_samples"]
                    cost = amount + 2 * step + spent + entry
                    lo = max((event.get("estimate") or (0,))[0], old_note.get("confirmed_z_value_floor", 0))
                    wider = rescale_forecast(tuple(values), protection["width"], lo)
                    if (max(fmean(value < cost for value in values), fmean(value < cost for value in wider)) <= .225
                            and worst_decile(wider) - cost >= -protection["tail_steps"] * step):
                        preparation = event
            else:
                eligible_at = None
        if status == "按平均净收益出价" and note.get("box_price_samples"):
            decisions[key] = event
            if preparation is None or overtaken_at is None or leader is None or type(key[0]) is not int:
                continue
            if key[0] != leader["model_bid"]["bid_number"] + 1:
                continue
            # A lead window ends at the first observed higher rank, even if the forecast arrives later.
            sent = preparation["seconds"]
            if overtaken_at - sent < UI_TIMING.incremental_seconds or type(target) is not int:
                continue
            old_value = preparation["my_bid_panel"]["amount"]
            filled = old_value + step
            original = quote_route(event, target, terms)
            if original["路径"] != "调价再确认" or panel.get("amount") != old_value or filled > target:
                continue
            prepared_panel = {**panel, "amount": filled}
            if filled == target:
                prepared_panel.update(confirm_label="确认出价", confirm_enabled=True)
            revised = quote_route({**event, "my_bid_panel": prepared_panel}, target, terms)
            original_time = original.get("所需秒")
            if original_time is None or revised.get("所需秒", float("inf")) >= original_time:
                continue
            cases.append({"先行画面":preparation.get("image"), "先行时点":sent, "被反超时点":overtaken_at,
                          "决定画面":event.get("image"), "决定时点":event["seconds"], "倒计时":event["timer"],
                          "报价金额":target, "提前可填金额":filled, "原路径":original, "拟预填路径":revised})
            preparation = None
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--active", type=Path, required=True)
    parser.add_argument("--from-round", type=int, required=True)
    parser.add_argument("--through", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lead-prefill", action="store_true", help="同时核对领先时提前调一档的真实盘口窗口")
    args = parser.parse_args()
    if not 0 < args.from_round <= args.through:
        parser.error("复核局次范围无效")
    report = audit(args.active,args.from_round,args.through,lead_prefill=args.lead_prefill)
    save(args.output,report)
    print(json.dumps(report["时序归因"],ensure_ascii=False))


if __name__ == "__main__":
    main()
