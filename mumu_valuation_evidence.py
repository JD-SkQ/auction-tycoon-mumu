"""Ablate the clues that were visible before the first live quote."""

from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path
from random import Random
from statistics import fmean, median

from mumu_auction_rl import load_validated_model
from mumu_box_value import CATALOG_PATH, match_order, read_catalog
from mumu_clue_sim import RecordedClues
from mumu_live_batch import AUTOPLAY_RECORDS, AUTOPLAY_STATS, read_journal


OPTIONS = ("录像重建基线", "盘面跨阶段记忆", "确认的线索表格", "记忆与表格", "仅直接线索")


def sample(events, model, catalog):
    transcripts = (RecordedClues(), RecordedClues(remember_board=True), RecordedClues(use_totals_table=True),
                   RecordedClues(remember_board=True, use_totals_table=True), RecordedClues())
    seen = set()
    for event in events:
        note = event.get("model_bid") or {}
        if (event["phase"] == "最终拍卖" and note.get("status") == "模型出价建议"
                and type(note.get("estimate")) is int and type(note.get("highest_before")) is int
                and note.get("attempts_before") == 5):
            estimates = {name: round(book.estimate(event,model.mean,model.clue_prior,catalog)[0])
                         for name,book in zip(OPTIONS,transcripts,strict=True)}
            return {"时点": event["seconds"], "剩余时间": event.get("timer"),
                    "最高可见价": note["highest_before"], "本局已用费用": note["fees"],
                    "可见盘面格数": len(event.get("cells", ())), "游戏区间": event.get("estimate"),
                    "盘面记忆确认轮廓": len(transcripts[1].board_memory.shapes),
                    "表格确认值": sum(1 for _ in transcripts[2].confirmed_table_values()),
                    "估价": {"实盘":note["estimate"], **estimates}}
        if event["phase"] == "最终拍卖":
            continue
        # An action row can repeat the same OCR sample without new visual evidence.
        token = event["seconds"], event["phase"], "experiment" in event
        if token in seen:
            continue
        seen.add(token)
        for book in transcripts[:-1]:
            book.observe(event)
        if "tab" not in event:
            visible = {key: val for key, val in event.items() if key not in ("history", "totals_table")}
            transcripts[-1].observe(visible)
    return None


def metrics(rows, name):
    errors = [d["估价"][name]-d["结算总价"] for d in rows]
    ranks = [(a["估价"][name]-b["估价"][name])*(a["结算总价"]-b["结算总价"])
             for a,b in combinations(rows,2) if a["结算总价"]!=b["结算总价"]]
    pairs = [(abs(d["估价"]["实盘"]-d["结算总价"]),abs(error)) for d,error in zip(rows,errors,strict=True)]
    savings = tuple(a-b for a,b in pairs)
    rng = Random(403)
    bootstrap = sorted(fmean(rng.choices(savings,k=len(savings))) for _ in range(2000))
    confident = [d for d in rows if d["最高可见价"] and
                 d["估价"][name] >= d["最高可见价"]+20_000+d["本局已用费用"]+60_000]
    return {"样本":len(rows),"平均绝对误差":round(fmean(map(abs,errors))),
            "误差中位数":round(median(map(abs,errors))),"平均高估":round(fmean(errors)),
            "正确比较高低比例":round(fmean(1 if x>0 else .5 if x==0 else 0 for x in ranks),4) if ranks else None,
            "比实盘每局减少的绝对误差":round(fmean(savings)),
            "实盘相对改善95%区间":[round(bootstrap[50]),round(bootstrap[1949])],
            "估值改变局数":sum(d["估价"][name]!=d["估价"]["实盘"] for d in rows),
            "按当时最低价仍高于六万余量的局":len(confident),
            "其中买入仍会净亏的局":sum(d["结算总价"]<d["最高可见价"]+20_000+d["本局已用费用"] for d in confident)}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data",type=Path,default=AUTOPLAY_RECORDS)
    cli.add_argument("--last",type=int,default=138)
    cli.add_argument("--output",type=Path,default=AUTOPLAY_STATS/"开价前线索贡献-预先划段验证.json")
    args=cli.parse_args()
    catalog=read_catalog(CATALOG_PATH)
    _,_,model=load_validated_model(AUTOPLAY_STATS/"四机器人-真实结算策略.json",
                                  AUTOPLAY_STATS/"四机器人-真实结算训练与验证.json",(args.data,),
                                  AUTOPLAY_STATS/"结算盘面-藏品统计.json")
    if model is None or model.clue_prior is None:
        raise ValueError("当前估值模型缺少线索先验")
    ledger=read_journal(args.data/"batch.jsonl")
    finished={d["folder"]:d for d in ledger if d["event"]=="完成一局"
              and match_order(d["folder"])[0]<=args.last}
    previous=[d["settlement"]["box_value"] for d in finished.values() if match_order(d["folder"])[0]<=97]
    center=round(median(previous))
    results=[]
    missing=[]
    for folder,row in finished.items():
        view=sample(read_journal(args.data/folder/"events.jsonl"),model,catalog)
        if view is None:
            missing.append(folder)
            continue
        view.update(局号=match_order(folder)[0],目录=folder,结算总价=row["settlement"]["box_value"])
        estimates=view["估价"]
        estimates["较早局历史中位数"]=center
        estimates["实盘估值七成与历史中位数三成"]=round(.7*estimates["实盘"]+.3*center)
        game=view["游戏区间"]
        low=max(200_000,game[0]) if game else 200_000
        high=min(400_000,game[1]) if game else 400_000
        estimates["限定区间中点"]=round((low+high)/2) if low<=high else center
        results.append(view)
    if not results:
        raise ValueError("缺少首次开价记录")
    groups={}
    for title,lo,hi in (("拟合期",1,97),("较早留出",98,119),("新留出",120,args.last)):
        rows=[d for d in results if lo<=d["局号"]<=hi]
        if rows:
            groups[title]={name:metrics(rows,name) for name in rows[0]["估价"]}
    report={"历史中位数":center,"按档期比较":groups,"逐局":results,"缺少首笔估值记录":missing}
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    for title,group in groups.items():
        print(title,{name:(item["平均绝对误差"],item["估值改变局数"]) for name,item in group.items()})


if __name__=="__main__":
    main()
