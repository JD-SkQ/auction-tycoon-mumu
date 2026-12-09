"""Track paired, prospective public-room trials against a zero-spend policy."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import fmean, median

from mumu_auction import ROUND_NEVER_STARTED_EVENTS

ZERO, CURRENT = "零投入", "现行策略"
TRIAL_FIELD = "public_policy_trial"


def observed_actions(summary: dict) -> dict:
    ranking = summary.get("last_visible_final_ranking") or []
    own = [row.get("amount") for row in ranking if row.get("seat") == "1P"]
    own_bid = own[0] if len(own) == 1 and type(own[0]) is int and own[0] >= 0 else None
    first = (summary.get("first_visible_own_bid") or {}).get("amount")
    if type(first) is int and first > 0:
        own_bid = max(first, own_bid or 0)
    fees = summary.get("clue_cost_receipt") or {}
    disclosed = fees.get("displayed_total")
    spent = disclosed if type(disclosed) is int and disclosed >= 0 and fees.get("unexplained") == 0 else None
    won = (summary.get("settlement") or {}).get("own_won")
    return {"own_bid": own_bid, "clue_and_rush_spent": spent, "own_won": won,
            "no_spend_or_bid_verified": own_bid == 0 and spent == 0 and won is False}


def verified_income(summary: dict, net: int | None, actions: dict) -> dict | None:
    """Reconcile the public-room wallet change with settlement and receipted expenses."""
    settlement = summary.get("settlement") or {}
    box, cost = (settlement.get(field) for field in ("box_value", "winner_cost"))
    spent = actions.get("clue_and_rush_spent")
    fee = (summary.get("lobby_bankroll_start") or {}).get("shown_entry_fee")
    if not all(type(value) is int for value in (net, box, cost, spent, fee)):
        return None
    own_margin = rebate = unsold = 0
    if actions.get("own_won") is True:
        final_bid = actions.get("own_bid")
        if type(final_bid) is not int or final_bid <= 0 or cost-final_bid not in {0, spent, fee, spent+fee}:
            return None
        own_margin = box-final_bid
    elif settlement.get("outcome") == "无人问津":
        if actions.get("own_bid") != 0 or settlement.get("my_delta") != net:
            return None
        unsold = net + spent + fee
    elif actions.get("own_won") is False:
        if cost <= 0:
            return None
        overpayment = max(0, cost-box)
        rebate = net + spent + fee
        if rebate not in {overpayment//4, (overpayment+3)//4}:
            return None
    else:
        return None
    if own_margin + rebate + unsold - spent - fee != net:
        return None
    return {"成交差额":own_margin, "对手超价返还":rebate, "流拍扣划":unsold,
            "线索与抢拍支出":spent, "入场费":fee}


def summarize_income(items: list[dict]) -> dict:
    sums = {}
    count = 0
    for item in items:
        if detail := item.get("verified_income"):
            count += 1
            for label, amount in detail.items():
                sums[label] = sums.get(label, 0) + amount
    return {"可拆解局数":count, "未拆解局数":len(items)-count, **sums}


class PublicPolicyTrial:
    def __init__(self, folder: Path, rows: list[dict], run_id: str, pairs: int):
        self.folder, self.run_id = folder, run_id
        digest = sha256(run_id.encode("utf-8")).hexdigest()
        self.report = folder / f"大众场零投入对照-{digest[:12]}.json"
        rng = Random(int(digest, 16))
        self.arms = [arm for _ in range(pairs) for arm in rng.sample((ZERO, CURRENT), k=2)]
        deferred = {row["folder"] for row in rows if row["event"] in ROUND_NEVER_STARTED_EVENTS}
        self.starts = {row["folder"]: assignment for row in rows if row["event"] == "开始一局"
                       and row["folder"] not in deferred and (assignment := row.get(TRIAL_FIELD))
                       and assignment["run_id"] == run_id}
        self.results = {row["folder"]: row[TRIAL_FIELD] for row in rows if row["event"] == "完成一局"
                        and row.get(TRIAL_FIELD, {}).get("run_id") == run_id}
        for name, result in self.results.items():
            source = self.folder/name/"summary.json"
            if ("observed_actions" not in result or "verified_income" not in result) and source.is_file():
                summary = json.loads(source.read_text(encoding="utf-8"))
                if "observed_actions" not in result:
                    result["observed_actions"] = observed_actions(summary)
                result["verified_income"] = verified_income(summary, result["wallet_net"], result["observed_actions"])

    def assign(self, name: str, role: str | None, model: str | None, *, clue_recheck: str | None = None) -> dict | None:
        if name in self.starts:
            return self.starts[name]
        if len(self.starts) == len(self.arms) or role is None or model is None:
            return None
        if self.starts and next(iter(self.starts.values()))["role"] != role:
            return None
        slot = len(self.starts)
        arm = self.arms[slot]
        assignment = {"run_id": self.run_id, "slot": slot+1, "pair": slot//2+1,
                      "arm": arm, "role": role, "model": model}
        if arm == ZERO and slot % 2:
            current = next(row for row in self.starts.values() if row["slot"] == slot)
            if current["model"] != model:
                assignment["model"] = current["model"]
                assignment["available_model"] = model
        if clue_recheck is not None:
            assignment["clue_recheck"] = clue_recheck
        self.starts[name] = assignment
        return assignment

    @property
    def finished(self) -> bool:
        return len(self.starts) == len(self.arms) and all(name in self.results for name in self.starts)

    def finish(self, name: str, net: int | None, summary: dict) -> dict | None:
        if name not in self.starts:
            return None
        assignment = self.starts[name]
        actions = observed_actions(summary)
        adherence = None
        if assignment["arm"] == ZERO:
            if any(type(value) is int and value > 0 for value in (actions["own_bid"], actions["clue_and_rush_spent"])):
                adherence = False
            elif actions["no_spend_or_bid_verified"]:
                adherence = True
        result = {**assignment, "wallet_net": net, "zero_spend_confirmed": adherence, "observed_actions":actions,
                  "verified_income":verified_income(summary, net, actions)}
        self.results[name] = result
        return result

    def report_data(self) -> dict:
        comparisons = {}
        summaries = {}
        for arm in (ZERO, CURRENT):
            values = []
            for item in self.results.values():
                if item["arm"] == arm and type(item["wallet_net"]) is int:
                    net = item["wallet_net"]
                    values.append(net)
                    comparisons.setdefault(item["pair"], {})[arm] = item
            summaries[arm] = {"钱包核实局数": len(values), "累计净收益": sum(values),
                              "每局平均净收益": round(fmean(values)) if values else None,
                              "单局净收益中位数": round(median(values)) if values else None,
                              "最大单局亏损": max(0, -min(values)) if values else None}
        by_model = {}
        for row in comparisons.values():
            if CURRENT not in row or ZERO not in row or row[ZERO]["zero_spend_confirmed"] is not True:
                continue
            current, zero = row[CURRENT], row[ZERO]
            by_model.setdefault(current["model"], []).append((current, zero))
        paired, model_summary = [], {}
        for model, results in by_model.items():
            gains = sorted(a["wallet_net"]-b["wallet_net"] for a,b in results)
            paired.extend(gains)
            passive = [a["wallet_net"] for a,_ in results if a.get("observed_actions", {}).get("no_spend_or_bid_verified")]
            without_rebates = [(a["wallet_net"]-receipt_a["对手超价返还"])-(b["wallet_net"]-receipt_b["对手超价返还"])
                               for a,b in results if (receipt_a := a.get("verified_income"))
                               and (receipt_b := b.get("verified_income"))]
            model_summary[model] = {"完整配对":len(results),
                                    "现行平均净收益":round(fmean(a["wallet_net"] for a,_ in results)),
                                    "零投入平均净收益":round(fmean(b["wallet_net"] for _,b in results)),
                                    "现行相对零投入平均净收益":round(fmean(gains)),
                                    "配对收益差中位数":round(median(gains)),
                                    "去掉最高收益差一组后的均值":round(fmean(gains[:-1])) if len(gains)>1 else None,
                                    "现行组可核实未出价未支出的局数":len(passive),
                                    "现行组未出价未支出收益合计":sum(passive),
                                    "现行组收益构成":summarize_income([a for a,_ in results]),
                                    "零投入组收益构成":summarize_income([b for _,b in results]),
                                    "两局均可拆解的配对数":len(without_rebates),
                                    "扣除已核实返还后差额":round(fmean(without_rebates)) if without_rebates else None}
        return {"试验标识": self.run_id, "预先分配顺序": self.arms, "已分配局数": len(self.starts),
                "已记录结果": len(self.results), "可核对的完整配对": len(paired),
                "现行相对零投入的平均配对收益": round(fmean(paired)) if len(by_model) == 1 else None,
                "两组": summaries, "各模型独立配对":model_summary, "逐局": self.results}

    def save(self):
        temporary = self.report.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.report_data(), ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        temporary.replace(self.report)


def main():
    from mumu_live_batch import read_journal

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--active", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--pairs", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    trial = PublicPolicyTrial(args.active, read_journal(args.active/"batch.jsonl"), args.run_id, args.pairs)
    if args.output.resolve() == trial.report.resolve():
        parser.error("输出须与运行中的对照文件分开")
    data = trial.report_data()
    args.output.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(data["各模型独立配对"],ensure_ascii=False),flush=True)


if __name__ == "__main__":
    main()
