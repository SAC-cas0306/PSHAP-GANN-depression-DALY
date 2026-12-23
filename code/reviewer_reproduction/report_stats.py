"""Create tables used to replace reviewer-response placeholders."""
from pathlib import Path
import json, re
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from scipy.spatial.distance import cdist
from sklearn.metrics import r2_score
import torch
import train

P=Path(__file__).resolve().parent
M=pd.read_csv(P/"metrics_val_test.csv")
A=pd.read_csv(P/"attention_summary.csv")
Q=pd.read_csv(P/"permutation_summary.csv")

def rows(age, case, split="test"):
    return M[(M.age==age)&(M.case==case)&(M.split==split)].iloc[0]

def context():
    out=[]
    for a in train.ages:
        full=rows(a,"base"); con=rows(a,"context")
        out.append(dict(age=a,full_r2_log=full.r2_log,context_r2_log=con.r2_log,delta_r2_log=full.r2_log-con.r2_log,
                        full_rmse_log=full.rmse_log,context_rmse_log=con.rmse_log,delta_rmse_log=full.rmse_log-con.rmse_log,
                        full_mae_log=full.mae_log,context_mae_log=con.mae_log,delta_mae_log=full.mae_log-con.mae_log,
                        full_r2_raw=full.r2_raw,context_r2_raw=con.r2_raw,delta_r2_raw=full.r2_raw-con.r2_raw))
    return pd.DataFrame(out)

def fold_table():
    out=[]
    for a in train.ages:
      for metric in ["r2_log","rmse_log","mae_log","r2_raw"]:
        z=M[(M.age==a)&M.case.str.match("fold[1-5]")&(M.split=="test")][metric].astype(float)
        out.append(dict(age=a,metric=metric,mean=z.mean(),sd=z.std(ddof=1),folds=";".join(f"{x:.6f}" for x in z)))
    return pd.DataFrame(out)

def sensitivity():
    cases=["base","history","iter","knn","drop","recent"]
    out=[]
    for a in train.ages:
      for c in cases:
       if len(M[(M.age==a)&(M.case==c)&(M.split=="test")]):
        r=rows(a,c)
        z=Q[(Q.age==a)&(Q.case==c)&(Q.seed==42)]
        # rank based on permutation delta MSE, not SHAP
        rank=" > ".join(z.sort_values("importance_delta_mse",ascending=False).feature.tolist()[:5])
        out.append(dict(age=a,case=c,r2_log=r.r2_log,rmse_log=r.rmse_log,mae_log=r.mae_log,top5_perm=rank))
    return pd.DataFrame(out)

def att():
    z=A[(A.case.isin(["plus","zero","base"])) & (A.seed==42) & A.split.str.startswith("attention_")].copy()
    z["group"]=z.split.str.replace("attention_","",regex=False)
    return z.groupby(["age","case","group"],as_index=False).mean(numeric_only=True)

def noid_rank():
    out=[]
    for a in train.ages:
        f=Q[(Q.age==a)&(Q.case=="base")&(Q.seed==42)].groupby("feature").importance_delta_mse.mean().sort_values(ascending=False)
        n=Q[(Q.age==a)&(Q.case=="noid")&(Q.seed==42)].groupby("feature").importance_delta_mse.mean().sort_values(ascending=False)
        ix=sorted(set(f.index)&set(n.index))
        rho=float(spearmanr([f[x] for x in ix],[n[x] for x in ix]).statistic) if len(ix)>1 else np.nan
        out.append(dict(age=a,spearman=rho,original_top=f.index[0] if len(f) else "",noid_top=n.index[0] if len(n) else "",original_rank=" > ".join(f.index),noid_rank=" > ".join(n.index)))
    return pd.DataFrame(out)

def main():
    context().to_csv(P/"context_only.csv",index=False)
    fold_table().to_csv(P/"country_holdout.csv",index=False)
    sensitivity().to_csv(P/"sensitivity_matrix.csv",index=False)
    att().to_csv(P/"attention_by_regularizer.csv",index=False)
    noid_rank().to_csv(P/"noid_permutation_rank.csv",index=False)
    print("context");print(context().to_string(index=False))
    print("fold");print(fold_table().to_string(index=False))
    print("sensitivity");print(sensitivity().to_string(index=False))
    print("attention");print(att().to_string(index=False))
    print("noid");print(noid_rank().to_string(index=False))
if __name__=="__main__": main()
