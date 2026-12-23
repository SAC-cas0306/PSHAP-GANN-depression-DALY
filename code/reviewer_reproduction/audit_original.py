"""Audit original v1/v2 checkpoints on train/validation/test with the submitted pipeline."""
from pathlib import Path
import sys, json, numpy as np, pandas as pd, torch
from sklearn.metrics import r2_score
PACKAGE_ROOT=Path(__file__).resolve().parents[1]
ROOT=PACKAGE_ROOT
CORE=PACKAGE_ROOT/"06_code/core_pipeline"
sys.path.insert(0,str(CORE))
from deep_daly_model import build_model_for_checkpoint
AGES=["10_14","15_19","20_24"]
def score(a,tag):
    ck=ROOT/f"models_original/best_{a}_daly_{tag}_model.pt"
    q=torch.load(ck,map_location="cpu",weights_only=False)
    meta=json.loads((ROOT/f"data_processed/model_inputs/model_input_{a}_daly_meta.json").read_text(encoding="utf8"))
    d=pd.read_csv(ROOT/f"data_processed/model_inputs/model_input_{a}_daly.csv")
    fs=[c for c in meta["feature_cols"] if c in q["feature_cols"]]; target=meta["target_col"]
    tr=d.year<=2016; va=d.year.between(2017,2019); te=d.year>=2020
    x=d[fs].copy()
    mu=pd.Series(q["mu"]); sd=pd.Series(q["sigma"]).replace(0,1)
    x=(x-mu[fs])/sd[fs]; x=x.fillna(0)
    vocab={int(k):int(v) for k,v in q["location_vocab"].items()}
    loc=d.location_id.map(vocab).fillna(0).astype(int).to_numpy()
    year=d.year.to_numpy(dtype=np.float32)
    y=d[target].to_numpy(dtype=np.float32)
    model=build_model_for_checkpoint(q["group_dims"],q["config"]["hidden_dim"],q["config"]["dropout"],len(vocab),q["year_min"],q["year_max"],architecture=q["architecture_version"])
    model.load_state_dict(q["model_state_dict"]);model.eval()
    out=[]
    with torch.no_grad():
      pred=model(torch.tensor(x.to_numpy(),dtype=torch.float32),torch.tensor(loc),torch.tensor(year))[0].numpy()
    for name,m in [("train",tr),("val",va),("test",te)]:
      yy=y[m];pp=pred[m];raw=np.expm1(yy);rawp=np.expm1(pp)
      out.append(dict(age=a,model=tag,split=name,n=int(m.sum()),r2_log=r2_score(yy,pp),rmse_log=float(np.sqrt(np.mean((yy-pp)**2))),mae_log=float(np.mean(np.abs(yy-pp))),r2_raw=r2_score(raw,rawp),rmse_raw=float(np.sqrt(np.mean((raw-rawp)**2))),mae_raw=float(np.mean(np.abs(raw-rawp)))))
    return out
rows=sum((score(a,t) for a in AGES for t in ["v1","v2"]),[])
pd.DataFrame(rows).to_csv(Path(__file__).with_name("original_audit.csv"),index=False)
print(pd.DataFrame(rows).to_string(index=False))

