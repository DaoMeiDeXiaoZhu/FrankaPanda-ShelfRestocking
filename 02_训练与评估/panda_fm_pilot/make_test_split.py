"""Freeze eight unused layouts for closed-loop testing. No policy metrics used."""
from pathlib import Path
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/"03_数据集/panda_ik_v2_A_1440"
RUN=ROOT/"04_训练结果/FM小样本_20261230"


def combination(row):
    return (tuple(sorted(row["combo_indices"])),tuple(sorted(row["lying_indices"])))


def main():
    split=json.loads((RUN/"split.json").read_text())
    rows={r["plan_id"]:r for r in map(json.loads,(DATA/"plan.jsonl").read_text().splitlines())}
    seen={combination(rows[i]) for i in split["train8"]}
    unavailable=split["train32"]+split["val"]
    reserved={combination(rows[i]) for i in unavailable}
    pools=[]
    # Match train8 and validation counts per K. K4 has no repeated combinations.
    for k,repeat in [(1,True),(1,False),(2,True),(3,True),(4,False),(4,False),(5,False),(6,True)]:
        pools.append(sorted(i for i,r in rows.items() if i not in unavailable and i>=112 and
                      not 728<=i<736 and r["k_drinks"]==k and
                      (combination(r) in seen if repeat else combination(r) not in reserved)))
    rng=np.random.default_rng(20261230)
    # Choose using only SKU, posture and initial assignment. No retries, paths,
    # previews, statistics or achieved scores are consulted.
    state=np.zeros((len(rows),6),dtype=int)
    leading=np.zeros((len(rows),6),dtype=int)
    for i,r in rows.items():
        state[i,r["combo_indices"]]=1
        state[i,r["lying_indices"]]=2
        leading[i,r['order'][0]]=1
    ids=np.column_stack([rng.choice(p,50000) for p in pools])
    up=(state[ids]==1).sum(1)
    down=(state[ids]==2).sum(1)
    first=leading[ids].sum(1)
    first_fallen=((state[ids]==2) & (leading[ids]==1)).sum((1,2))
    ok=(down.sum(1)==13)&(up.min(1)>0)&(down.min(1)>0)&np.any(state[ids[:,4]]!=state[ids[:,5]],1)
    ok &= first_fallen>=2
    indices=np.flatnonzero(ok)
    penalty=(up**2+down**2+first**2).sum(1)+15*(first==0).sum(1)
    winner=int(indices[penalty[indices].argmin()])
    chosen=ids[winner].tolist()
    repeat=[i for i in chosen if combination(rows[i]) in seen]
    novel=[i for i in chosen if combination(rows[i]) not in reserved]
    assert len(repeat)==len(novel)==4
    assert len({rows[i]["seed"] for i in chosen+unavailable})==48
    assert len({combination(rows[i]) for i in chosen})==8
    assert (up[winner]+down[winner]).sum()==26
    result=dict(test=chosen,seen=repeat,unseen=novel,
                upright_per_sku=up[winner].tolist(),lying_per_sku=down[winner].tolist(),
                first_per_sku=first[winner].tolist(),first_lying=int(first_fallen[winner]),
                seeds=[rows[i]["seed"] for i in chosen],selection_seed=20261230,
                note="Seen denotes a combination repeated in both training sets. Unseen excludes train32 and val. All layouts and seeds are disjoint from train8, train32 and val.")
    out=RUN/"test.json"
    if out.exists():
        if json.loads(out.read_text())!=result:
            raise ValueError("Existing frozen test split differs")
    else:
        out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    main()
