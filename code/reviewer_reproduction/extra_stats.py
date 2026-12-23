from pathlib import Path
import pandas as pd, numpy as np
P=Path(__file__).resolve().parent
M=pd.read_csv(P/"metrics_val_test.csv"); Q=pd.read_csv(P/"permutation_summary.csv")
out=[]
for a in ["10_14","15_19","20_24"]:
  z=Q[(Q.age==a)&Q.case.str.match("fold[1-5]")&(Q.split.str.startswith("perm_"))]
  tops=[]
  for c,g in z.groupby("case"):
    tops.append(g.groupby("feature").importance_delta_mse.mean().idxmax())
  out.append(dict(age=a,fold_top_counts="; ".join(f"{x}={tops.count(x)}" for x in sorted(set(tops)))))
pd.DataFrame(out).to_csv(P/"fold_top_counts.csv",index=False)
rows=[]
for a in ["10_14","15_19","20_24"]:
  for fold in range(1,6):
    f=M[(M.age==a)&(M.case==f"fold{fold}")&(M.split=="test")].iloc[0]
    s=M[(M.age==a)&(M.case==f"space{fold}")&(M.split=="test")].iloc[0]
    rows.append(dict(age=a,fold=fold,fold_r2=float(f.r2_log),space_r2=float(s.r2_log),delta_r2=float(s.r2_log-f.r2_log),fold_rmse=float(f.rmse_log),space_rmse=float(s.rmse_log)))
pd.DataFrame(rows).to_csv(P/"space_vs_fold.csv",index=False)
print(pd.DataFrame(out).to_string(index=False));print(pd.DataFrame(rows).groupby("age").mean(numeric_only=True).to_string())
