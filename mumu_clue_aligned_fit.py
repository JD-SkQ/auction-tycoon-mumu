"""Fit or review clue choices with the established final-auction policy frozen."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import fmean

from mumu_auction_opponent_styles import prepare_clue_competition, recorded_clue_competition
from mumu_auction_planner_replay import (empirical_box_values, fit_opponent, live_clue_view, markets_near_value, observed_purchase_panels, opponents,
                                        preceding_rush_profiles, react_to_focal_quotes, recorded_peer_markets, worst_decile)
from mumu_auction_sim import wallet_after_entry
from mumu_clue_sim import identified_box_values, late_clue_priority
from mumu_clue_withdrawal import fit_withdrawal_models, portable_withdrawal_artifact
from mumu_generic_selfplay import (FINAL, PASS, SEATS, BargainValuePolicy, RoleSkills,
                                   checkpoint_clue_model, collect_clue_pairs, load_weights, paired_interval, recorded_room_context,
                                   train_clue_pairs, weight_arrays, without_paid_outlines)
from mumu_model_selection import expected_policy
from mumu_live_policy import LIVE_PROFIT_AGGRESSION, rescale_forecast
from mumu_opponent_replies import market_cases
from mumu_reply_windows import fit_profile, room_replies
from mumu_role_learning import RoleEncoder
from mumu_role_strategy_eval import ROLES


def clue_content(pair):
    view = pair.view
    rule = view.cards[(pair.offer-1) % 3].rule
    confirmed = (*view.private_clues, *view.public_clues)
    if len(identified_box_values(confirmed)) == 1:
        return "已有整箱总价"
    if rule.scope and rule.metric and any(answer.scope == rule.scope and answer.metric == rule.metric
                                          and answer.number is not None for answer in confirmed):
        return "重复已确认数值"
    if rule.full_artwork:
        return "完整藏品图案"
    if rule.metric and late_clue_priority(rule, confirmed) >= 3:
        return "直接金额或可配合推导金额"
    if rule.metric:
        return "其他数值"
    if "品质" in rule.reveals or "品类" in rule.reveals:
        return "揭示品质或品类"
    if "轮廓" in rule.reveals:
        return "仅轮廓"
    return "其他线索"


def summarize_pair_content(pairs):
    groups = defaultdict(lambda: defaultdict(list))
    for pair in pairs:
        phase = "付费选购" if pair.view.phase == 0 else "线索竞价"
        content = clue_content(pair)
        groups[phase]["全部"].append(pair)
        groups[phase][content].append(pair)
        groups[phase]["现用策略会选这一笔" if pair.chosen_in_baseline else "现用策略会选其他动作"].append(pair)
        if pair.chosen_in_baseline:
            groups[phase][f"基线实际选择的{content}"].append(pair)
        if pair.view.phase == 2 and pair.view.legal_prices[pair.offer] > 5*pair.view.cards[pair.offer-4].price:
            groups[phase]["报价高于起拍价五倍"].append(pair)
    report = {}
    for phase, buckets in groups.items():
        report[phase] = {}
        for name, rows in buckets.items():
            layouts = defaultdict(list)
            for pair in rows:
                layouts[pair.recording].append(pair.gain)
            by_layout = [fmean(gains) for gains in layouts.values()]
            report[phase][name] = {"配对数":len(rows), "独立盘面":len(layouts),
                "按盘面等权净收益差":round(fmean(by_layout)),
                "按独立盘面重采样95%区间":paired_interval(by_layout) if len(by_layout) > 1 else None,
                "付费动作改善的配对数":sum(pair.gain > 0 for pair in rows),
                "付费动作变差的配对数":sum(pair.gain < 0 for pair in rows),
                "后续终拍实际报价序列变化":sum(pair.bid_quotes != pair.wait_quotes for pair in rows),
                "等待时未报价而付费后报价":sum(not pair.wait_quotes and bool(pair.bid_quotes) for pair in rows),
                "等待时报价而付费后未报价":sum(bool(pair.wait_quotes) and not pair.bid_quotes for pair in rows),
                "报价不变但总付费增加":sum(pair.bid_quotes == pair.wait_quotes and pair.fee_change > 0 for pair in rows),
                "报价不变且净收益降低":sum(pair.bid_quotes == pair.wait_quotes and pair.gain < 0 for pair in rows),
                "每次平均报价":round(fmean(pair.view.legal_prices[pair.offer] for pair in rows)),
                "平均线索总扣款变化":round(fmean(pair.fee_change for pair in rows), 2)}
    return report


def summarize_free_orders(pairs):
    groups = defaultdict(list)
    for pair in pairs:
        groups["全部"].append(pair)
        groups[clue_content(pair)].append(pair)
    result = {}
    for label, samples in groups.items():
        by_box = defaultdict(list)
        for pair in samples:
            by_box[pair.recording].append(pair.gain)
        gains = [fmean(values) for values in by_box.values()]
        result[label] = {"对照次数": len(samples), "独立盘面": len(gains),
                         "改选后的每次净收益变化": round(fmean(gains)),
                         "按盘面重采样95%区间": paired_interval(gains) if len(gains) > 1 else None,
                         "改选净收益改善次数": sum(pair.gain > 0 for pair in samples),
                         "改选净收益变差次数": sum(pair.gain < 0 for pair in samples),
                         "终拍报价顺序变化次数": sum(pair.bid_quotes != pair.wait_quotes for pair in samples),
                         "改选后的平均线索扣款变化": round(fmean(pair.fee_change for pair in samples), 2)}
    return result


def summarize_withdrawals(pairs):
    buckets = defaultdict(list)
    for pair in pairs:
        base = pair.view.cards[pair.offer-4].price
        multiple = pair.view.legal_prices[pair.offer] // base
        buckets["所有再次跟价机会"].append(pair)
        if pair.chosen_in_baseline:
            buckets["现用策略继续跟价"].append(pair)
        buckets[clue_content(pair)].append(pair)
        if multiple >= 5:
            buckets["达到5倍起价"].append(pair)
        if multiple >= 15:
            buckets["达到15倍起价"].append(pair)
        if multiple >= 30:
            buckets["达到30倍起价"].append(pair)

    def outcome(rows, delta):
        by_table = defaultdict(list)
        for pair in rows:
            by_table[pair.recording].append(delta(pair))
        values = [fmean(changes) for changes in by_table.values()]
        return {"平均净收益差": round(fmean(values)), "独立盘面95%区间": paired_interval(values) if len(values) > 1 else None}

    def award_counts(rows):
        result = {}
        for index, label in enumerate(("跟价", "先等待", "退出这条竞价")):
            awards = [(pair.view.seat, pair.withdrawal.awards[index]) for pair in rows]
            paid = [award.price for seat, award in awards if award is not None and award.seat == seat]
            result[label] = {"我方获得": len(paid), "对手获得": sum(award is not None and award.seat != seat
                         for seat, award in awards), "我方获得时平均成交价": round(fmean(paid)) if paid else None}
        return result

    return {name: {"对照次数": len(rows), "独立盘面": len({pair.recording for pair in rows}),
                   "先等待后又追同一条次数": sum(pair.withdrawal.rebid_after_pass for pair in rows),
                   "跟价减先等待": outcome(rows, lambda pair:pair.gain),
                   "跟价减退出这条竞价": outcome(rows, lambda pair:pair.bid_net-pair.withdrawal.net),
                   "先等待减退出这条竞价": outcome(rows, lambda pair:pair.wait_net-pair.withdrawal.net),
                   "跟价比退出多付的平均线索费": round(fmean(pair.withdrawal.bid_fee_difference for pair in rows)),
                   "这条线索的归属及单独扣款": award_counts(rows),
                   "跟价与退出的终拍报价序列不同": sum(pair.bid_quotes != pair.withdrawal.final_quotes for pair in rows)}
            for name, rows in buckets.items()}


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("room-prices", "audit", "current", "training-snapshot", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--model", type=Path)
    mode.add_argument("--diagnostic-snapshot", type=Path, help="用单独留出的录像核对不同内容的付费线索")
    parser.add_argument("--data", type=Path, action="append", required=True)
    parser.add_argument("--seat-roles", type=Path)
    parser.add_argument("--episodes", type=int, default=2_400)
    parser.add_argument("--seed", type=int, default=20_261_204)
    parser.add_argument("--forecast-width", type=float, default=1.5)
    parser.add_argument("--role", choices=tuple(ROLES), default="佩洛伊斯", help="固定我方训练角色")
    parser.add_argument("--clue-phase", choices=("purchase", "auction", "both"), default="purchase")
    parser.add_argument("--free-order", action="store_true", help="诊断中将现用已选的免费卡与当时可用的另一张免费卡配对")
    parser.add_argument("--auction-withdrawal", action="store_true", help="对比继续跟价、等一手、退出本轮同一条线索竞价")
    parser.add_argument("--same-price-ranking", action="store_true", help="训练按信息评分的同价付费卡排序候选")
    parser.add_argument("--paired-draw-ranking", action="store_true", help="同价排序只比较相同抽取规则，两种选择使用同一抽样")
    parser.add_argument("--purchase-versus-wait", action="store_true", help="使用共享内容特征，拟合选购和等待的整局收益差")
    parser.add_argument("--recorded-purchase-context", action="store_true", help="拟合时复用同角色录像的选购卡组、时钟及可核实对手")
    parser.add_argument("--royal-cap", type=int, help="富豪场线索诊断使用的终拍报价上限")
    parser.add_argument("--terminal-tail-guard", nargs=2, type=float, metavar=("估值倍率", "最多亏损档数"))
    parser.add_argument("--contested-clue-margin", type=float, default=0.)
    parser.add_argument("--gain-loss", choices=("huber", "mse"), default="huber")
    parser.add_argument("--calibrated-market", action="store_true", help="用已核实的线索竞价预算、终拍金额和真人跟价")
    parser.add_argument("--late-reply-odds", type=float, default=1., help="模拟中随机提高五秒后跟价赔率的上限")
    parser.add_argument("--tail-loss-weight", type=float, default=0., help="对多亏超过一个报价档位的部分额外计入训练目标")
    parser.add_argument("--options-per-world", type=int, default=1, help="每个模拟盘面比较的不同线索动作数上限")
    parser.add_argument("--quote-tail-weight", type=float, default=0., help="在报价若直接成交会大亏时额外调整训练目标")
    parser.add_argument("--current-avoids-paid-outlines", action="store_true", help="配对训练沿用实盘的付费轮廓过滤")
    parser.add_argument("--observed-clue-own-actions", action="store_true",
                        help="用实盘所见的已提交操作作为线索动作历史")
    args = parser.parse_args()
    if args.episodes < SEATS or args.forecast_width <= 0:
        parser.error("模拟盘数至少为四，估值宽度须大于零")
    if args.free_order and args.clue_phase != "purchase":
        parser.error("免费线索顺序比较使用选购阶段")
    if args.same_price_ranking and (args.free_order or args.auction_withdrawal or args.clue_phase != "purchase"
                                    or args.model is None or args.model.suffix.lower() != ".json"):
        parser.error("同价排序用于独立训练选购阶段的 JSON 候选")
    if args.paired_draw_ranking and not args.same_price_ranking:
        parser.error("共用抽样用于同价卡排序")
    if args.purchase_versus_wait and (not args.same_price_ranking or args.paired_draw_ranking):
        parser.error("选购与等待对照使用共享选购评分，且没有第二张供共用抽样的卡片")
    if args.recorded_purchase_context and not (args.same_price_ranking and args.calibrated_market):
        parser.error("录像选购环境用于采用已校准对手的选购评分训练")
    if args.auction_withdrawal and not (args.calibrated_market and args.clue_phase == "auction"):
        parser.error("退出线索竞价使用已校准的线索竞价对手")
    if args.royal_cap is not None and not (args.free_order or args.auction_withdrawal or args.same_price_ranking):
        parser.error("此报价上限用于富豪场线索诊断")
    if args.terminal_tail_guard is not None:
        width, steps = args.terminal_tail_guard
        if args.royal_cap is None or not (1. <= width < float("inf") and 0. <= steps < float("inf")):
            parser.error("终拍尾损保护需要富豪场报价上限及合法的估值倍率和最多亏损档数")
    if not 0. <= args.contested_clue_margin < float("inf") or (args.contested_clue_margin and args.royal_cap is None):
        parser.error("争价线索门槛需要富豪场报价上限及非负有限倍率")
    if not 1. <= args.late_reply_odds < float("inf") or (args.late_reply_odds != 1. and not args.calibrated_market):
        parser.error("五秒后跟价赔率上限须为不小于1的有限数，且需要实录对手校准")
    if any(not 0. <= weight < float("inf") or (weight and not args.model)
           for weight in (args.tail_loss_weight, args.quote_tail_weight)):
        parser.error("尾部损失权重须为非负有限数，并且只用于训练生成候选权重")
    if args.options_per_world < 1:
        parser.error("每个模拟盘面的线索动作上限至少为1")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)

    ordered_ids = list(dict.fromkeys(json.loads(args.training_snapshot.read_text(encoding="utf-8"))))
    if len(ordered_ids) < 8:
        parser.error("实验至少需要八局有时间顺序的真机录像")
    if args.diagnostic_snapshot:
        training_ids = set(ordered_ids)
        held_ids = set(json.loads(args.diagnostic_snapshot.read_text(encoding="utf-8")))
        if not held_ids or training_ids & held_ids:
            parser.error("付费线索诊断需要独立且未参与拟合的录像")
    else:
        # The room loader requires an independent layout group. Keep its latest portion out of fitting.
        cutoff = len(ordered_ids) - max(2, len(ordered_ids) // 8)
        training_ids, held_ids = set(ordered_ids[:cutoff]), set(ordered_ids[cutoff:])
    rosters = json.loads(args.seat_roles.read_text(encoding="utf-8"))["席位角色"] if args.seat_roles else {}
    checkpoint = torch.load(args.current, weights_only=True, map_location="cpu")
    make, training, test, encoder, info = recorded_room_context(
        args.data, args.room_prices, args.audit, read_card_stars=True, empirical_mean=True,
        coin_scale=checkpoint["coin_scale"], training_ids=training_ids, validation_ids=held_ids, seat_roles=rosters,
    )
    room, opening, step, entry = (info[key] for key in ("场次", "最终起拍", "最小加价", "入场费"))
    if (checkpoint["schema"] != 2
            or (args.royal_cap is None and room != "新贵场")
            or (args.royal_cap is not None and (room != "富豪场" or args.royal_cap < opening))):
        parser.error("诊断需要带角色输入的现用模型。富豪场线索诊断须指定合法报价上限")
    encoder = RoleEncoder(encoder.categories, coin_scale=encoder.coin_scale)
    weights = weight_arrays(load_weights(args.current, encoder, room))
    uses_base_head = args.free_order or args.auction_withdrawal or args.same_price_ranking
    if checkpoint.get("clue_value_state") is not None and not uses_base_head:
        parser.error("此实验以尚未配置独立线索分支的现用模型为基线")
    base_head = checkpoint_clue_model(checkpoint) if uses_base_head else None
    base_clues = weight_arrays(base_head) if base_head is not None else None

    rebate = info["亏损补贴比例假设"]
    totals = tuple(profile.value for profile in training)
    center = fmean(totals)
    historical_ids = {profile.id for profile in training}
    records = [row for row in room_replies(tuple(args.data), room, opening, step) if row.identity in historical_ids]
    market = fit_opponent(training, records, opening, step, info["大额加价"])
    response_delays = tuple(delay for delay, _ in market["all_leads"] if delay is not None)
    jump_rate = market["large_jump_games"] / max(1, market["visible_market_games"])
    rival_prices = tuple(max(profile.rival_bids) for profile in training)
    starts = [profile.market_offers[0].seconds for profile in training if not profile.rush_fee and profile.market_offers]
    replies = [case.reply.delay for profile in training if profile.market_offers
               for case in market_cases(profile.id, profile.market_offers, step=step) if case.reply]
    wallets = [profile.own_opening_wallet for profile in training
               if wallet_after_entry(profile.own_opening_wallet, entry) is not None]
    rush_ids = {profile.id for profile in test} if args.diagnostic_snapshot else historical_ids
    if args.same_price_ranking:
        rush_ids = rush_ids | {profile.id for profile in test}
    rush = preceding_rush_profiles(args.data, room, opening, step, rush_ids)
    limit = max((profile.ordinary_price or 0 for profile in training), default=1_600)
    observed = recorded_peer_markets(args.data, training, opening, step) if args.diagnostic_snapshot or args.calibrated_market or args.free_order else ()
    tapes = tuple(trace for _, trace in observed)
    profile_values = {profile.id:profile.value for profile in training}
    tape_values = tuple(profile_values[identity] for identity, _ in observed)
    clue_windows = recorded_clue_competition(training) if args.calibrated_market else {}
    focal_replies = None
    align_recorded_clock = args.calibrated_market and room == "新贵场"
    if args.calibrated_market:
        leads = [case for row in records for case in row.cases if case.lead_seat == 0]
        markups = tuple(case.reply.markup for case in leads if case.reply and case.reply.markup >= step)
        if len(tapes) < 8 or len(leads) < 12 or len(markups) < 5 or not any(clue_windows.values()):
            parser.error("校准市场需要完整线索竞价、终拍和本人被跟价的训练录像")
        focal_replies = fit_profile(leads, "price_clock_bidders", censor_deadline=True), markups

    locations = {folder.name:folder for folder in args.data}
    recorded_menus = {}
    recorded_market_by_game = dict(observed)
    if args.recorded_purchase_context:
        from mumu_elite_rollout import recorded_events

        for sample in training+test:
            source, match = sample.id.split("/", 1)
            summary_path = locations[source]/match/"summary.json"
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if summary.get("lobby_role") != args.role:
                continue
            panels = observed_purchase_panels(recorded_events(summary_path, recover_auction_receipts=False))
            if panels:
                recorded_menus[sample.id] = panels
    for sample in training+test:
        if sample.id in rosters:
            continue
        source, match = sample.id.split("/", 1)
        summary_path = locations[source]/match/"summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if len(seats := summary.get("public_seat_roles") or ()) == SEATS:
            rosters[sample.id] = seats

    def prepare_match(world, profile, seed, focus, *, traces=(), pressure=None, reactive=False):
        rng = Random(seed ^ 782030)
        world.wallets = tuple((profile.own_opening_wallet or wallet) if seat == focus else
                              rng.choice(wallets) if wallets and room != "富豪场" else wallet
                              for seat, wallet in enumerate(world.wallets))
        if traces and (args.calibrated_market or args.free_order):
            traces = markets_near_value(profile.value, tape_values, traces)
        trace = (recorded_market_by_game.get(profile.id) if args.recorded_purchase_context else None)
        if trace is None and traces:
            trace = Random(seed ^ 41609).choice(traces)
        if panels := recorded_menus.get(profile.id):
            world.use_observed_purchase_panels(focus, panels)
        world.final_timing = (30., 5., .25 if trace is not None else .75)
        if room in ("新贵场", "富豪场"):
            world.purchase_waiters = frozenset((focus,))
        clue_competition = prepare_clue_competition(world, clue_windows, focus, seed)
        rivals, _ = opponents(seed, focus, rush.get(profile.id, ()), limit, encoder.coin_scale,
                              extreme_count=int(seed % 5 == 0) if pressure is None else pressure,
                              step=step, jump_rate=jump_rate, starts=starts, delays=replies,
                              market_trace=trace, preserve_market_reply=trace is not None,
                              clue_competition=clue_competition, preserve_market_prices=args.calibrated_market or args.free_order,
                              market_rotation_slack=SEATS * world.final_timing[2]
                              if trace is not None and align_recorded_clock else None)
        if reactive:
            late_odds = Random(seed ^ 215009).uniform(1., args.late_reply_odds) if args.late_reply_odds != 1. else 1.
            rivals = react_to_focal_quotes(rivals, focus, *focal_replies, seed, Counter(), bid_step=step,
                                           late_reply_odds=late_odds)
        recorded = iter(rosters.get(profile.id, (None,) * SEATS)[1:])
        roles = tuple(ROLES[args.role] if seat == focus else ROLES.get(next(recorded, None), RoleSkills())
                      for seat in range(SEATS))
        aggression = LIVE_PROFIT_AGGRESSION if checkpoint.get("heterogeneous_aggression") else None
        return roles, tuple(rivals.get(seat) for seat in range(SEATS)), aggression

    def final_policy(view):
        price = view.legal_prices.get(FINAL)
        if price is None or not 1 < view.timer_seconds <= 10:
            return PASS
        if args.royal_cap is not None and price > args.royal_cap:
            return PASS
        values = empirical_box_values(view, totals, center, args.forecast_width)
        cost = price + view.spent + entry
        if fmean(value < cost for value in values) > .225:
            return PASS
        if args.terminal_tail_guard is not None:
            width, max_loss_steps = args.terminal_tail_guard
            wider = rescale_forecast(values, width, 0.)
            if fmean(value < cost for value in wider) > .225 or cost-worst_decile(wider) > max_loss_steps*step:
                return PASS
        return expected_policy(view, totals, rival_prices, step, rebate, 0, response_delays,
                               entry_fee=entry, price_forecast=values)

    def learner(seed, *, aggression):
        policy = BargainValuePolicy(encoder, Random(seed), 0, weights, None, allow_paid_clues=True,
                                    allow_clue_auction=(not uses_base_head or bool(checkpoint.get("clue_auctions_trained"))),
                                    clue_weights=base_clues, aggression=aggression, paid_margin_factor=args.contested_clue_margin,
                                    paid_margin_on_contested_clues=bool(args.contested_clue_margin))
        policy.final_policy = final_policy
        return policy

    def prepare_view(view):
        view = live_clue_view(view, observed_own_actions=args.observed_clue_own_actions)
        return without_paid_outlines(view) if args.current_avoids_paid_outlines else view

    phases = {"purchase": (0,), "auction": (2,), "both": (0, 2)}[args.clue_phase]
    if args.diagnostic_snapshot:
        scenarios = {"常规对手":partial(prepare_match, pressure=0), "1名激进对手":partial(prepare_match, pressure=1)}
        if tapes:
            scenarios["录像节奏对手"] = partial(prepare_match, traces=tapes, pressure=0)
        if focal_replies is not None:
            scenarios["录像节奏对手·我方领先后跟价"] = partial(prepare_match, traces=tapes, pressure=0, reactive=True)
        outcomes = {}
        for label, setup in scenarios.items():
            pairs = list(collect_clue_pairs(make, test, args.episodes, Random(args.seed), learner, None, limit,
                         encoder.coin_scale, phases=phases, match_setup=setup, prepare_view=prepare_view,
                         compare_free_orders=args.free_order, options_per_world=args.options_per_world,
                         review_auction_withdrawal=args.auction_withdrawal))
            if args.auction_withdrawal:
                outcomes[label] = summarize_withdrawals(pairs)
            else:
                outcomes[label] = summarize_free_orders(pairs) if args.free_order else summarize_pair_content(pairs)
            print(label, "完成线索动作配对", len(pairs), flush=True)
        method = ("固定同一盘面、对手及线索决策前的历史。仅比较现用模型已经选择的免费卡与当时可取得的另一张免费卡，随后由现用策略按各自盘面行动。"
                  if args.free_order else "每个样本对照同盘、同对手、同一决策前历史，仅改变一笔付费线索动作或等待，随后沿用现行策略。净收益包含后续变化，竞价报价可能没有成交。")
        if args.auction_withdrawal:
            method = "只选我方对这条线索出过价、且现在可以再次跟价的位置。固定盘面、对手与决策前历史，对比立即跟价、等待一次和本轮不再报这一条。退出后还能竞价其他线索。"
        report = {"口径":method,"场次":room,"富豪场报价上限":args.royal_cap,
                  "现用模型SHA256":sha256(args.current.read_bytes()).hexdigest(),
                  "终拍估值区间倍率":args.forecast_width, "终拍尾损保护":args.terminal_tail_guard,
                  "争价线索提高门槛":args.contested_clue_margin,
                  "角色":args.role, "五秒后跟价赔率上限":args.late_reply_odds,
                  "拟合对手与线索池的录像":[profile.id for profile in training],
                  "独立录像":[profile.id for profile in test], "每组模拟次数":args.episodes,
                  "对手实录校准":args.calibrated_market,
                  "跳过纯轮廓付费选购":args.current_avoids_paid_outlines,
                  "线索动作历史":"仅使用实际提交" if args.observed_clue_own_actions else "包含模拟等待",
                  "录像节奏对手来源":[identity for identity, _ in observed], "结果":outcomes}
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        return
    if args.auction_withdrawal:
        from threadpoolctl import threadpool_limits

        setup = partial(prepare_match, traces=tapes, reactive=True)
        pairs = list(collect_clue_pairs(make, training, args.episodes, Random(args.seed), learner, None, limit,
                     encoder.coin_scale, phases=(2,), match_setup=setup, prepare_view=prepare_view,
                     options_per_world=args.options_per_world, review_auction_withdrawal=True))
        with threadpool_limits(limits=1):
            models, training_stats = fit_withdrawal_models(pairs, seed=args.seed, typical_step=step)
        identities = [profile.id for profile in training]
        digest = sha256(args.current.read_bytes()).hexdigest()
        artifact = {"schema":1,"models":models,"base_sha256":digest,"room":room,"training_recordings":identities}
        if args.model.suffix.lower() == ".json":
            args.model.write_text(json.dumps(portable_withdrawal_artifact(artifact),ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        else:
            import joblib

            joblib.dump(artifact,args.model)
        report = {"场次":room,"角色":args.role,"现用模型SHA256":digest, "较早拟合录像":identities,
                  "训练结果":training_stats, "用于训练的同盘配对":summarize_withdrawals(pairs),"已发布":False}
        args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n", encoding="utf-8")
        print("退出线索竞价训练配对",len(pairs),flush=True)
        return
    setup = (partial(prepare_match, traces=tapes, pressure=0, reactive=args.calibrated_market)
             if args.calibrated_market or args.free_order else prepare_match)
    if args.same_price_ranking:
        from mumu_clue_purchase_rank import fit_purchase_rankers, replay_purchase_ranking

        def same_price_pairs(profiles, count: int, seed: int):
            return list(collect_clue_pairs(make, profiles, count, Random(seed), learner, None, limit,
                        encoder.coin_scale, phases=(0,), match_setup=setup, prepare_view=prepare_view,
                        options_per_world=args.options_per_world, compare_same_price_orders=not args.purchase_versus_wait,
                        pair_purchase_draws=args.paired_draw_ranking))

        fit_profiles = [profile for profile in training if profile.id in recorded_menus] if args.recorded_purchase_context else training
        review_profiles = [profile for profile in test if profile.id in recorded_menus] if args.recorded_purchase_context else test
        if args.recorded_purchase_context and (len(fit_profiles) < 12 or len(review_profiles) < 4):
            parser.error("实际菜单训练需要至少12个训练盘面和4个留出盘面")
        pairs = same_price_pairs(fit_profiles, args.episodes, args.seed)
        print("同价选购训练配对", len(pairs), flush=True)
        models, stats = fit_purchase_rankers(pairs, step=step, seed=args.seed, against_wait=args.purchase_versus_wait)
        if args.purchase_versus_wait and args.quote_tail_weight:
            risk_models, _ = fit_purchase_rankers(pairs, step=step, seed=args.seed, against_wait=True,
                                                  quote_tail_weight=args.quote_tail_weight)
            models.update({f"尾损修正·{name}": model for name,model in risk_models.items()})
        digest = sha256(args.current.read_bytes()).hexdigest()
        identities = [profile.id for profile in training]
        artifact = {"schema":1, "models":models, "base_sha256":digest, "room":room, "role":args.role,
                    "matching_draws_only":args.paired_draw_ranking,
                    "step":step, "training_recordings":identities, "internal_validation_recordings":[p.id for p in test]}
        held = same_price_pairs(review_profiles, max(SEATS, args.episodes//5), args.seed ^ 41561)
        validation = replay_purchase_ranking(held, models, step=step)
        args.output.write_text(json.dumps({"场次":room,"角色":args.role,"基线模型":digest,"训练":stats,
                               "等范围卡片共用抽样":args.paired_draw_ranking,
                               "原选购菜单覆盖盘面":len(recorded_menus),
                               "拟合录像":identities,"内部留出":artifact["internal_validation_recordings"],
                               "内部留出同价动作":validation, "已发布":False}, ensure_ascii=False, indent=2)+"\n",
                               encoding="utf-8")
        args.model.write_text(json.dumps(artifact, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        print("同价选购内部留出配对",len(held),flush=True)
        return
    head, report = train_clue_pairs(encoder, make, training, args.episodes, Random(args.seed), learner, None, limit,
                                    phases=phases, match_setup=setup, prepare_view=prepare_view,
                                    gain_loss=args.gain_loss, compare_free_orders=args.free_order,
                                    loss_tail=(step, args.tail_loss_weight) if args.tail_loss_weight else None,
                                    options_per_world=args.options_per_world,
                                    quote_tail=(step, args.quote_tail_weight) if args.quote_tail_weight else None)
    if head is None:
        raise RuntimeError("模拟未生成线索动作配对")
    source_digest = sha256(args.current.read_bytes()).hexdigest()
    candidate = ({**checkpoint, "free_clue_value_state": head.state_dict()} if args.free_order else
                 {**checkpoint, "clue_value_state": head.state_dict(), "clue_value_phases": phases})
    if args.observed_clue_own_actions:
        candidate["free_clue_head_observed_own_actions" if args.free_order else "clue_head_observed_own_actions"] = True
    torch.save(candidate, args.model)
    report.update({"场次": room, "角色": args.role, "基线主网络SHA256": source_digest, "随机种子": args.seed,
                   "五秒后跟价赔率上限":args.late_reply_odds,
                   "估值区间宽度": args.forecast_width, "训练录像": [profile.id for profile in training],
                   "对手实录校准": args.calibrated_market,
                   "按录像原时点恢复相同跟价":align_recorded_clock,
                   "跳过纯轮廓付费选购":args.current_avoids_paid_outlines,
                   "线索动作历史":"仅使用实际提交" if args.observed_clue_own_actions else "包含模拟等待",
                   "读取布局但未参与训练": [profile.id for profile in test],
                   "本次改变": ("估算现用策略选择免费时，改选其他免费线索的整局净收益"
                                if args.free_order else "估算付费线索相对等待的整局净收益，冻结现用主网络和终拍规则"),
                   "线索阶段" if args.free_order else "付费阶段": [{0: "选购", 2: "竞价"}[phase] for phase in phases],
                   "富豪场报价上限": args.royal_cap, "已发布": False})
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pair_count = report["免费线索改选配对数" if args.free_order else "付费动作与等待配对数"]
    print(f"已生成 {pair_count} 次有实盘终拍约束的配对", flush=True)


if __name__ == "__main__":
    main()
