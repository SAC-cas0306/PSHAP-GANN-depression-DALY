"""Summarise the re-estimation cache without claiming permutation scores are SHAP."""
import os
os.environ.setdefault("OMP_NUM_THREADS","1")
from pathlib import Path
import sys, json, re
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import r2_score
import train

OUT=Path(__file__).resolve().parent
C=OUT/"cache"
torch.set_num_threads(1)

def pred(model,x,ids):
    model.eval()
    with torch.no_grad():
        return train.forward(model,x[ids])[0].numpy(), train.forward(model,x[ids])[2].numpy()

def row_for(age,case,seed=42):
    path=C/f"{age}_{case}_{seed}.pt"
    if not path.exists(): return []
    c,x,y,off,d,masks=train.dataset(age,case)
    z=torch.load(path,map_location="cpu",weights_only=False)
    model=train.model(c)
    model.load_state_dict(z["state"])
    result=[]
    for split,ids in zip(("train","val","test"),masks):
        p,a=pred(model,x,ids)
        true=y.numpy()[ids]
        rawtrue=np.expm1(true+off[ids]); rawp=np.expm1(p+off[ids])
        result.append(dict(age=age,case=case,seed=seed,split=split,n=len(ids),
                           r2_log=r2_score(true,p),rmse_log=float(np.sqrt(np.mean((true-p)**2))),
                           mae_log=float(np.mean(np.abs(true-p))),
                           r2_raw=r2_score(rawtrue,rawp),
                           rmse_raw=float(np.sqrt(np.mean((rawtrue-rawp)**2))),
                           mae_raw=float(np.mean(np.abs(rawtrue-rawp)))))
        if split=="test":
            if a.ndim==2 and a.shape[1]:
                for gi,g in enumerate(c["groups"]):
                    result.append(dict(age=age,case=case,seed=seed,split="attention_"+g,
                                       n=len(ids),mean_attention=float(a[:,gi].mean())))
            # Permute one normalized input column at a time within the test fold.
            base=np.mean((true-p)**2)
            cols=list(sum(c["groups"].values(),[]))
            for j,col in enumerate(cols):
                xp=x[ids].clone()
                gen=torch.Generator().manual_seed(20261215+j)
                xp[:,j]=xp[torch.randperm(len(ids),generator=gen),j]
                pp,_=pred(model,xp,np.arange(len(ids)))
                result.append(dict(age=age,case=case,seed=seed,split="perm_"+col,
                                   n=len(ids),importance_delta_mse=float(np.mean((true-pp)**2)-base)))
    return result

def main():
    cases=sorted({p.name.rsplit("_",2)[1] for p in C.glob("*_42.pt")})
    # The split above is ambiguous for old1 and fold1. Use the filename stem explicitly.
    cases=set()
    for p in C.glob("*_42.pt"):
        m=re.match(r"^(10_14|15_19|20_24)_(.+)_42$",p.stem)
        if m: cases.add(m.group(2))
    rows=[]
    for age in train.ages:
        for case in sorted(cases):
            rows.extend(row_for(age,case))
        for seed in range(43,47):
            rows.extend(row_for(age,"base",seed))
    df=pd.DataFrame(rows)
    df.to_csv(OUT/"reestimation_summary.csv",index=False)
    # compact matrices for responses
    metrics=df[df.split.isin(["val","test"])].copy()
    metrics.to_csv(OUT/"metrics_val_test.csv",index=False)
    att=df[df.split.str.startswith("attention_",na=False)].copy()
    att.to_csv(OUT/"attention_summary.csv",index=False)
    perm=df[df.split.str.startswith("perm_",na=False)].copy()
    perm["feature"]=perm.split.str.replace("perm_","",regex=False)
    perm.to_csv(OUT/"permutation_summary.csv",index=False)
    print("rows",len(df),"metrics",len(metrics),"attention",len(att),"perm",len(perm))

if __name__=="__main__":
    main()
