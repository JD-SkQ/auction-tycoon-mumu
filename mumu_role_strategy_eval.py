"""Compare role skills, risk levels and clue spending on the same four-seat deals."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
from random import Random

from mumu_auction_sim import Aggression, DEFAULT_OPENING, FINAL_ATTEMPTS, FREE_CLUE_LIMIT, SIMULATED_ENTRY_FEE, STEP, UNSOLD_PENALTY
from mumu_clue_sim import ClueRule
from mumu_generic_selfplay import FINAL, PASS, RUSH, RoleSkills, evaluate, fixed_policy, match_context, match_number
from mumu_live_batch import AUTOPLAY_RECORDS, AUTOPLAY_STATS
from mumu_market_strategy import information_priority


def reveal(*fields, categories=(), grade=None):
    return ClueRule(fields, None, categories, grade, None, None, None, None, None)


def count_group(kind, value, *, categories=(), grade=None):
    return ClueRule((), "总件数", categories, grade, None, None, None, None, (kind, value))


COLLECTIBLES = "收藏纪念"
ROLES = {
    "通用角色": RoleSkills(),
    "挽昼": RoleSkills(high_star_deck=True),
    "佩洛伊斯": RoleSkills(free_clues=FREE_CLUE_LIMIT),
    "蕾米埃尔": RoleSkills(opening_clues=((), (), (), (reveal("品质"),))),
    "星见雅": RoleSkills(opening_clues=tuple((reveal("轮廓", "品质", grade=grade),) for grade in ("C", "B", "A"))),
    "薇薇安": RoleSkills(steal_rounds=(2, 3)),
    "卡芙卡": RoleSkills(opening_clues=((count_group("品质", "Z", grade="Z"),),)),
    "南宫羽": RoleSkills(opening_clues=((reveal("轮廓", categories=("珠宝饰品", COLLECTIBLES)),),)),
    "艾莲": RoleSkills(opening_clues=(
        (count_group("品类", COLLECTIBLES, categories=(COLLECTIBLES,)),),
        (reveal("轮廓", categories=(COLLECTIBLES,)),),
        (reveal("品质", "品类", categories=(COLLECTIBLES,)),),
    ), category_fraction=(4, COLLECTIBLES, 3)),
    "赛维里安": RoleSkills(auction_reveal=2),
    "叶瞬光": RoleSkills(category_rounds=(1, 2, 3), category_fields=("轮廓", "品质"), unique_categories=True),
    "菲欧妮": RoleSkills(extra_first_round_purchase=1, additional_rush_clues=2),
    "妮可": RoleSkills(category_rounds=(1, 2), category_fields=("品质", "品类"), known_rarity_outline_round=4),
}
ROLES = {name:replace(skills,name=name) for name,skills in ROLES.items()}
LEVELS = (0, 25, 50, 75, 100)
SPENDING = ("零支出", "付费购买", "购买或竞价", "提前竞拍")
BIDDING = {"单笔跳价": 1, "有限跟价": 3}


def final_bid_actions(view, aggression: Aggression, remaining: int) -> tuple[int, ...]:
    cap = view.estimate-view.spent-40_000+aggression.valuation_adjustment
    if remaining <= 0:
        return ()
    return tuple(action for action, price in view.legal_prices.items() if action >= FINAL and price <= cap)


def policy_for(aggression: Aggression, spending: str, attempts: int):
    cap_adjustment = aggression.valuation_adjustment
    budget = aggression.clue_budget if spending in ("付费购买", "购买或竞价") else 0

    def choose(view):
        legal = view.legal_prices
        if view.phase == 3:
            remaining = attempts - sum(event.action >= RUSH for event in view.own_actions)
            affordable = final_bid_actions(view, aggression, remaining)
            if not affordable:
                return PASS
            return max(affordable) if remaining == 1 else min(affordable)
        if (spending == "提前竞拍" and view.phase == 1 and RUSH in legal
                and view.estimate-view.spent-legal[RUSH]+cap_adjustment >= view.opening_price+80_000):
            return RUSH
        if view.phase not in (0, 2) or (view.phase == 2 and spending != "购买或竞价"):
            return PASS
        free = view.phase == 0 and view.free_left > 0
        if not free and (view.spent >= budget or view.evidence >= 2.8):
            return PASS
        threshold = max(2, 5-(view.round-1)) if free else 3
        candidates = []
        for action, price in legal.items():
            if not 1 <= action <= 6 or not 0 <= price <= budget-view.spent:
                continue
            rule = view.cards[(action-1) % 3].rule
            priority = information_priority(rule)
            if priority >= threshold:
                candidates.append((priority, -price, action))
        return max(candidates)[2] if candidates else PASS

    return choose


def rival_policies(seed: int):
    # Use the same opponents in every comparison made with this seed.
    rng = Random(seed ^ 0x7E56)
    reserves = rng.sample((0, 20_000, 40_000, 60_000, 80_000), 3)
    return tuple(fixed_policy(reserve, trade=rng.random() < .5) for reserve in reserves)


def main() -> None:
    parser = argparse.ArgumentParser(description="按角色、激进度和线索投入做多局 CPU 配对模拟")
    parser.add_argument("--data", type=Path, default=AUTOPLAY_RECORDS)
    parser.add_argument("--audit", type=Path, default=AUTOPLAY_STATS / "结算盘面-抗跟价验证快照.json")
    parser.add_argument("--additional-audit", type=Path)
    parser.add_argument("--repeat", type=int, default=24, help="每副盘面的随机发牌次数，使用 4 的倍数轮换席位")
    parser.add_argument("--bidding", choices=("两种", *BIDDING), default="两种")
    parser.add_argument("--suite", choices=("全组合", "技能对照"), default="全组合")
    parser.add_argument("--artwork-prices", action="store_true", help="模拟完整图案都能查到图鉴单价时的效果")
    parser.add_argument("--seed", type=int, default=49683)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeat < 4 or args.repeat % 4:
        parser.error("发牌次数须为正的 4 的倍数")
    build_match, _, test, _ = match_context(args.data, args.audit, args.additional_audit, read_card_stars=True)

    def make_match(profile, seed, *, recorded=False):
        return build_match(profile, seed, recorded=recorded, artwork_prices=args.artwork_prices)
    options = {}
    roles = {}
    comparisons = {}
    modes = BIDDING if args.bidding == "两种" else {args.bidding: BIDDING[args.bidding]}
    for role, skills in ROLES.items():
        for level in (50, 75, 100) if args.suite == "技能对照" else LEVELS:
            aggression = Aggression(level)
            for spending in SPENDING if aggression.clue_budget and (args.suite == "全组合" or level == 75) else SPENDING[:1]:
                for mode, attempts in modes.items():
                    name = f"{role}/{level}/{spending}/{mode}"
                    policy = policy_for(aggression, spending, attempts)
                    options[name] = lambda seed, policy=policy: policy
                    roles[name] = skills
                    comparisons[name] = {"比同角色零支出50档": f"{role}/50/零支出/{mode}",
                                         "比同配置通用角色": f"通用角色/{level}/{spending}/{mode}"}
                    if spending != "零支出":
                        comparisons[name]["比同档零支出"] = f"{role}/{level}/零支出/{mode}"
                    if mode == "有限跟价" and "单笔跳价" in modes:
                        comparisons[name]["比同配置单笔跳价"] = f"{role}/{level}/{spending}/单笔跳价"
    results = evaluate(make_match, test, options, args.repeat, rivals=rival_policies, seed_base=args.seed,
                       roles=roles, comparisons=comparisons, purchase_limit=1)
    report = {"参与模拟角色": list(ROLES), "发牌次数每副": args.repeat, "随机种子": args.seed,
              "候选留出局号": [match_number(profile) for profile in test],
              "大众场规则": {"最低起拍价": DEFAULT_OPENING, "最小加价": STEP, "每人最终报价次数": FINAL_ATTEMPTS,
                            "流拍每人扣款": UNSOLD_PENALTY, "每人模拟入场费": SIMULATED_ENTRY_FEE},
              "最终报价": {"可用方式与最多报价次数": modes,
                           "最后一次": "在模型出价门槛以内优先选择可用的最大报价"},
              "模拟线索投入": "75档全局上限5000，100档全局上限10000，按实际买入或竞得费用扣除",
              "普通每轮付费购买名额": 1,
              "模拟完整图案可查询单价": args.artwork_prices,
              "提前竞拍": "独立比较，不花钱买线索。公共阶段估值扣除抢拍价格后，超过起拍价8万才发起",
              "结果": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(f"已模拟 {len(results)} 种组合，每种 {next(iter(results.values()))['配对局数']} 局")


if __name__ == "__main__":
    main()
