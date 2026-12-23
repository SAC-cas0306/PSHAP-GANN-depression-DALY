from pathlib import Path
import numpy as np,pandas as pd,torch
from scipy.stats import wilcoxon,ttest_rel
import train
P=Path(__file__).resolve().parent
rows=[]
for a in train.ages:
 c,x,y,off,d,(_,_,te)=train.dataset(a,"base")
 m1=train.model(c);m1.load_state_dict(torch.load(P/"cache"/f"{a}_base_42.pt",map_location="cpu",weights_only=False)["state"]);m1.eval()
 cc,xx,yy,oo,dd,(_,_,tt)=train.dataset(a,"context")
 m2=train.model(cc);m2.load_state_dict(torch.load(P/"cache"/f"{a}_context_42.pt",map_location="cpu",weights_only=False)["state"]);m2.eval()
 with torch.no_grad():
  p1=train.forward(m1,x[te])[0].numpy(); p2=train.forward(m2,xx[tt])[0].numpy()
 true=y.numpy()[te]
 e1=np.abs(true-p1);e2=np.abs(true-p2)
 rows.append(dict(age=a,mean_abs_error_full=e1.mean(),mean_abs_error_context=e2.mean(),delta_mae=e1.mean()-e2.mean(),
                  paired_t_p=ttest_rel(e1,e2).pvalue,paired_wilcoxon_p=wilcoxon(e1,e2).pvalue,
                  paired_sq_t_p=ttest_rel((true-p1)**2,(true-p2)**2).pvalue))
pd.DataFrame(rows).to_csv(P/"context_paired_tests.csv",index=False);print(pd.DataFrame(rows).to_string(index=False))
