"""Relative value of the clues lost when our seat advances the auction."""

from collections import defaultdict
from copy import deepcopy
from dataclasses import replace
from statistics import fmean

from mumu_generic_selfplay import paired_interval


def additional_clues(known, supplied):
    seen = set(known)
    added = []
    for clue in supplied:
        if clue not in seen:
            added.append(clue)
            seen.add(clue)
    return tuple(added)


def restore_clues(policy, early, later, seat):
    player = early.players[seat]
    observed = (*early.public_clues, *player.private)
    public = additional_clues(observed, later.public_clues)
    private = additional_clues((*observed, *public), later.players[seat].private)
    if not public and not private:
        return policy

    book = deepcopy(player.book)
    for clue in (*public, *private):
        book.learn(clue)
    estimate, evidence = book.estimate(early.mean, early.prior)
    visible = tuple(book.items.values())

    def choose(view):
        return policy(replace(view, estimate=estimate, evidence=evidence, board=visible,
                              public_clues=(*view.public_clues, *public), private_clues=(*view.private_clues, *private)))

    return choose


def information_effects(early, later, actual, round_, order, focus, policies):
    """Keep rush fees, reward, clocks, and public actions, varying only final observations."""
    def run(seats):
        branch = early.branch_final()
        team = tuple(restore_clues(policy, early, later, seat) if seat in seats else policy
                     for seat, policy in enumerate(policies()))
        branch.final(round_, order, team)
        return branch.settle(round_, order)

    if run(()) != actual:
        raise RuntimeError("原样重放的抢拍终拍与原结算不一致")
    mine = (focus,)
    rivals = tuple(seat for seat in order if seat != focus)
    base = actual.profit[focus]
    own = run(mine).profit[focus]
    theirs = run(rivals).profit[focus]
    both = run(order).profit[focus]
    return {"只恢复我方少获线索": own-base, "只恢复对手少获线索": theirs-base,
            "双方都恢复": both-base, "双方共同影响减去各自影响": both-own-theirs+base}


def summarize_information(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["盘面"]].append(row)
    effects = {}
    effect_names = [key for key in rows[0] if key != "盘面"] if rows else []
    for name in effect_names:
        means = [fmean(row[name] for row in values) for values in groups.values()]
        effects[name] = {"每个触发盘面净增量均值": round(fmean(means)),
                         "独立盘面重采样95%区间": paired_interval(means) if len(means) > 1 else None}
    return {"触发配对数": len(rows), "独立盘面": len(groups), "恢复线索相对原抢拍终拍的净增量": effects}
