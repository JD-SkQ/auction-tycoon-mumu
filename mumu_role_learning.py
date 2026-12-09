"""Continue the four-seat value model with role-aware observations."""

from __future__ import annotations

import argparse
from collections import Counter, deque
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from random import Random

import numpy as np
import torch
from torch import nn

from mumu_auction_sim import Aggression, SEATS, SIMULATED_ENTRY_FEE, STEP, UNSOLD_PENALTY
from mumu_final_advantage import AGGRESSIVE
from mumu_generic_selfplay import ACTIONS, FINAL, PASS, RUSH, Encoder, ValuePolicy, evaluate, match_context, match_number, value_network, weight_arrays
from mumu_live_batch import AUTOPLAY_RECORDS, AUTOPLAY_STATS
from mumu_role_strategy_eval import ROLES, final_bid_actions, policy_for, rival_policies


RULE_ATTEMPTS = 3
MIN_OVERRIDE_GAIN = 4_000


class RoleEncoder(Encoder):
    def __init__(self, categories, *, show_role=True, coin_scale=1.):
        super().__init__(categories, coin_scale=coin_scale)
        self.show_role = show_role

    def __call__(self, view):
        personal = np.asarray((*(self.show_role and view.role == name for name in ROLES), view.free_left/3, view.aggression/100,
                               *self.recent(view.cards, 3, 1, self.card_rating)), dtype=np.float32)
        return np.concatenate((super().__call__(view), personal))

    @staticmethod
    def card_rating(card):
        # The current schema was trained with one through five stars; six was missing.
        stars = card.stars or 0
        return (stars/5 if 1 <= stars <= 5 else 0.,)


class RoleValuePolicy(ValuePolicy):
    def __init__(self, encoder, rng, epsilon, weights, aggression, *, allow_paid=True):
        super().__init__(encoder, rng, epsilon, weights, quote_reserve=40_000-aggression.valuation_adjustment)
        self.aggression = aggression
        self.allow_paid = allow_paid

    def available_actions(self, view):
        limit = self.aggression.clue_budget
        rush_limit = max(0, self.aggression.level-50)*600
        return tuple(action for action in super().available_actions(view)
                     if action == PASS or action >= FINAL or view.legal_prices[action] == 0
                     or (self.allow_paid and view.spent+view.legal_prices[action] <= (rush_limit if action == RUSH else limit)))

    def __call__(self, view):
        return super().__call__(replace(view, aggression=self.aggression.level))


def expand_checkpoint(path, encoder, example, *, room="大众场"):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (saved.get("schema") not in (1, 2) or tuple(saved["actions"]) != ACTIONS
            or tuple(saved["categories"]) != tuple(encoder.categories) or saved.get("room", "大众场") != room
            or saved.get("coin_scale", 1.) != encoder.coin_scale):
        raise ValueError("初始模型的观测或动作顺序与当前编码不符")
    features = len(encoder(example))
    if saved["schema"] == 2:
        if tuple(saved["roles"]) != tuple(ROLES) or saved["features"] != features:
            raise ValueError("角色检查点的角色顺序或输入宽度与当前编码不符")
        model = value_network(features)
        model.load_state_dict(saved["state"])
        return model, features, features
    original_features = len(Encoder(tuple(encoder.categories), coin_scale=encoder.coin_scale)(example))
    if saved["features"] != original_features:
        raise ValueError("初始模型输入宽度不符")
    original = value_network(original_features)
    original.load_state_dict(saved["state"])
    expanded = value_network(features)
    with torch.no_grad():
        expanded[0].weight.zero_()
        expanded[0].weight[:, :original_features].copy_(original[0].weight)
        expanded[0].bias.copy_(original[0].bias)
        expanded[2].load_state_dict(original[2].state_dict())
        actual = expanded(torch.from_numpy(encoder(example)))
        expected = original(torch.from_numpy(encoder(example)[:original_features]))
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    return expanded, features, original_features


def train(model, encoder, make_match, training, episodes, rng):
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003)
    memory = deque(maxlen=48_000)
    role_counts = Counter()
    weights = weight_arrays(model)
    role_pool = tuple(ROLES.values())
    for i in range(episodes):
        seed = rng.getrandbits(63)
        world = make_match(rng.choice(training), seed, recorded=True).replay(
            roles=tuple(rng.choices(role_pool, k=SEATS)), purchase_limit=1)
        aggressions = [Aggression(rng.choice((0,25,50,75,100))) for _ in range(SEATS)]
        epsilon = .07+.24*(1-i/episodes)
        agents = [RoleValuePolicy(encoder, Random(seed^(seat+101)), epsilon, weights, aggr)
                  for seat,aggr in enumerate(aggressions)]
        active = tuple(range(SEATS)) if i % 2 == 0 else (rng.randrange(SEATS),)
        policies = tuple(agent if seat in active else policy_for(aggressions[seat], "零支出", 3)
                         for seat,agent in enumerate(agents))
        result = world.run(policies)
        for seat in active:
            role_counts[world.roles[seat].name] += 1
            profit = result.profit[seat]
            tail_weight = (100-aggressions[seat].level)*.002
            target = (profit-max(0,-profit)*tail_weight)/STEP
            memory.extend((state,action,target) for state,action in agents[seat].trajectory)
        if (i+1) % 12 == 0 and memory:
            for _ in range(7):
                x,a,y = zip(*rng.sample(memory,min(256,len(memory))),strict=True)
                scores = model(torch.from_numpy(np.stack(x))).gather(1,torch.tensor(a)[:,None]).squeeze(1)
                loss = nn.functional.smooth_l1_loss(scores,torch.tensor(y,dtype=torch.float32))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            weights = weight_arrays(model)
        if (i+1) % 400 == 0 or i+1 == episodes:
            print(f"完成 {i+1}/{episodes} 局角色自博弈",flush=True)
    return dict(role_counts)


def final_positions(encoder, make_match, profiles, episodes, rng):
    """Evaluate alternatives from the current position, then resume the rule."""
    states, actions, references, gains, counts = [], [], [], [], Counter()
    role_pool = tuple(ROLES.values())
    for i in range(episodes):
        seed = rng.getrandbits(63)
        focus = i % SEATS
        aggression = Aggression(rng.choice((50, 75, 75, 100)))
        rule = policy_for(aggression, "零支出", RULE_ATTEMPTS)
        opponents = rival_policies(seed) if i % 2 else AGGRESSIVE
        team = (*opponents[:focus], rule, *opponents[focus:])
        role = role_pool[(i // SEATS + i % SEATS) % len(role_pool)]
        other_roles = rng.sample([r for r in role_pool if r != role], SEATS-1)
        world = make_match(rng.choice(profiles), seed, recorded=True).replay(
            roles=tuple((*other_roles[:focus], role, *other_roles[focus:])), purchase_limit=1)

        def collect(view, turn):
            if view.seat != focus:
                return
            remaining = RULE_ATTEMPTS - sum(event.action >= RUSH for event in view.own_actions)
            eligible = final_bid_actions(view, aggression, remaining)
            if not eligible:
                return
            order = world.orders[view.round-1]
            reference = rule(view)
            profits = {}
            for action in (PASS, *eligible):
                branch = world.branch_final()
                branch.final(view.round, order, team, start=turn, first_action=action)
                profits[action] = branch.settle(view.round, order).profit[focus]
            features = encoder(replace(view, aggression=aggression.level))
            for action, profit in profits.items():
                if action != reference:
                    states.append(features)
                    actions.append(action)
                    references.append(reference)
                    gains.append((profit-profits[reference])/STEP)
                    counts[(view.role, ACTIONS[action])] += 1

        world.run(team, observe_final=collect)
        if (i+1) % 600 == 0 or i+1 == episodes:
            print(f"已复盘 {i+1}/{episodes} 局，比较 {len(gains)} 个最终竞拍动作", flush=True)
    if not gains:
        raise ValueError("训练盘面没有最终竞拍的合法替代动作")
    return torch.from_numpy(np.stack(states)), torch.tensor(actions), torch.tensor(references), torch.tensor(gains), counts


def train_final_override(model, encoder, make_match, profiles, episodes, rng):
    states, actions, references, gains, counts = final_positions(encoder, make_match, profiles, episodes, rng)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003)
    for _ in range(14):
        for batch in torch.randperm(len(gains)).split(256):
            scores = model(states[batch])
            pair = torch.stack((actions[batch], references[batch]), dim=1)
            proposed, rule = scores.gather(1, pair).unbind(1)
            loss = nn.functional.mse_loss(proposed-rule, gains[batch])
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
    return {role: {action:count for (owner, action), count in counts.items() if owner == role} for role in ROLES}


def final_override_policy(encoder, weights, aggression):
    rule = policy_for(aggression, "零支出", RULE_ATTEMPTS)
    incoming, bias, outgoing, output_bias = weights
    changed = False

    def choose(view):
        nonlocal changed
        reference = rule(view)
        if changed or view.phase != 3 or reference == PASS:
            return reference
        remaining = RULE_ATTEMPTS - sum(event.action >= RUSH for event in view.own_actions)
        eligible = (PASS, *final_bid_actions(view, aggression, remaining))
        features = encoder(replace(view, aggression=aggression.level))
        scores = np.maximum(features @ incoming + bias, 0) @ outgoing + output_bias
        best = max(eligible, key=scores.__getitem__)
        if (scores[best]-scores[reference])*STEP > MIN_OVERRIDE_GAIN:
            changed = True
            return best
        return reference

    return choose


def compare(make_match, test, factories, references, repeat, seed, role_names=tuple(ROLES), *, rivals=rival_policies):
    policies, skills, comparisons = {}, {}, {}
    for role in role_names:
        for key, factory in factories.items():
            label = f"{role}/{key}"
            policies[label], skills[label] = factory, ROLES[role]
            comparisons[label] = {f"比{reference}":f"{role}/{reference}" for reference in references}
    return evaluate(make_match,test,policies,repeat,rivals=rivals,seed_base=seed,
                    roles=skills,comparisons=comparisons,purchase_limit=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=AUTOPLAY_RECORDS)
    parser.add_argument("--audit",type=Path,default=AUTOPLAY_STATS/"结算盘面-抗跟价验证快照.json")
    parser.add_argument("--initial",type=Path,default=AUTOPLAY_STATS/"通用角色-四人自主学习.pt")
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--report",type=Path,required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--audit-model",action="store_true",help="读取已保存角色模型，对照原版、零付费和屏蔽角色标签")
    mode.add_argument("--final-advantage",action="store_true",help="用同一出价时点的收益差续训，规则负责免费线索")
    parser.add_argument("--episodes",type=int,default=2400)
    parser.add_argument("--repeat",type=int,default=8)
    parser.add_argument("--seed",type=int,default=61980)
    args=parser.parse_args()
    if (not args.audit_model and args.episodes < 24) or args.repeat < 4 or args.repeat % 4:
        parser.error("训练至少 24 局，验证次数至少 4 且须为 4 的倍数")
    if not args.audit_model and args.model.resolve() == args.initial.resolve():
        parser.error("续训模型须保存到与初始模型不同的路径")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    make_match, training, test, encoder = match_context(args.data,args.audit,None,synthetic_bounds=None,read_card_stars=True)
    training = [profile for profile in training if make_match(profile,args.seed,recorded=True) is not None]
    if not training:
        raise ValueError("没有可按实录箱值恢复的训练盘面")
    example = []
    make_match(training[0],args.seed,recorded=True).run((lambda view: example.append(view) or PASS,)*SEATS)
    encoder = RoleEncoder(tuple(encoder.categories))
    chooser = Aggression(75)
    if args.audit_model:
        model, _, _ = expand_checkpoint(args.model,encoder,example[0])
        weights = weight_arrays(model)
        hidden_role = RoleEncoder(tuple(encoder.categories), show_role=False)
        policies = {"续训":lambda s:RoleValuePolicy(encoder,Random(s),0,weights,chooser),
                    "续训零付费":lambda s:RoleValuePolicy(encoder,Random(s),0,weights,chooser,allow_paid=False),
                    "屏蔽角色标签":lambda s:RoleValuePolicy(hidden_role,Random(s),0,weights,chooser),
                    "同角色规则":lambda s:policy_for(chooser,"零支出",3)}
        roles = ("佩洛伊斯", "蕾米埃尔", "星见雅", "卡芙卡")
        checks = compare(make_match,test,policies,("续训","同角色规则"),args.repeat,args.seed^0x31F4,roles)
        args.report.write_text(json.dumps({"模型":str(args.model.resolve()), "评估激进度":75,
                                           "验证盘面次数":args.repeat,"结果":checks},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        print(f"已核对 {len(checks)} 种费用与角色输入组合",flush=True)
        return
    model, features, original_features = expand_checkpoint(args.initial,encoder,example[0])
    before=weight_arrays(model)
    rng = Random(args.seed)
    if args.final_advantage:
        counts = train_final_override(model,encoder,make_match,training,args.episodes,rng)
    else:
        counts = train(model,encoder,make_match,training,args.episodes,rng)
    after=weight_arrays(model)
    rule_factory = lambda s:policy_for(chooser,"零支出",RULE_ATTEMPTS)
    if args.final_advantage:
        policies = {"最终出价差值续训":lambda s:final_override_policy(encoder,after,chooser),
                    "续训前相同干预":lambda s:final_override_policy(encoder,before,chooser),
                    "同角色规则":rule_factory}
        report = {name:compare(make_match,test,policies,("续训前相同干预","同角色规则"),
                               args.repeat,args.seed^0x31F4,rivals=rivals)
                  for name,rivals in (("混合对手",rival_policies),("积极对手",AGGRESSIVE))}
    else:
        policies = {"续训":lambda s:RoleValuePolicy(encoder,Random(s),0,after,chooser),
                    "续训前":lambda s:RoleValuePolicy(encoder,Random(s),0,before,chooser),
                    "同角色规则":rule_factory}
        report=compare(make_match,test,policies,("续训前","同角色规则"),args.repeat,args.seed^0x31F4)
    warm_start={"路径":str(args.initial.resolve()),"SHA256":sha256(args.initial.read_bytes()).hexdigest(),
                "原输入数":original_features,"续训输入数":features}
    checkpoint = {"schema":2,"features":features,"actions":ACTIONS,"categories":tuple(encoder.categories),
                  "roles":tuple(ROLES),"state":model.state_dict(),"warm_start":warm_start}
    output={"续训起点":warm_start,"训练局数":args.episodes,"训练四席同时学习局数":(args.episodes+1)//2,
            "训练分角色学习席位":counts,"训练盘面":[match_number(p) for p in training],
            "候选留出盘面":[match_number(p) for p in test],"评估每盘面发牌":args.repeat,"评估激进度":75,
            "规则":{"入场费":SIMULATED_ENTRY_FEE,"流拍每人扣款":UNSOLD_PENALTY},"结果":report}
    if args.final_advantage:
        config = {"最低预期收益增量":MIN_OVERRIDE_GAIN,"每局最多改动决策":1,"最多有效报价":RULE_ATTEMPTS}
        checkpoint["final_override"] = config
        output.pop("训练分角色学习席位")
        output.pop("训练四席同时学习局数")
        output.update({"最终竞拍干预": config, "每角色替代动作样本": counts})
    torch.save(checkpoint,args.model)
    args.report.write_text(json.dumps(output,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    combinations = sum(len(rows) for rows in report.values()) if args.final_advantage else len(report)
    print(f"已核对 {combinations} 种角色和策略组合",flush=True)


if __name__ == "__main__":
    main()
