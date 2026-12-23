"""Country-level residual Moran's I on the archived v1 test predictions.

The geometry is Natural Earth 5.1.2 centroids in geo.csv.  The p value is a
two-sided permutation test over country residuals, 9999 fixed-seed draws.
"""
from pathlib import Path
import numpy as np, pandas as pd
P=Path(__file__).resolve().parent
PACKAGE_ROOT=P.parents[1]
geo=pd.read_csv(PACKAGE_ROOT/"data_processed/geo.csv").set_index("location_id")
lat=np.deg2rad(geo.lat.to_numpy()); lon=np.deg2rad(geo.lon.to_numpy())
xyz=np.c_[np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)]
dist=np.sqrt(np.maximum(0,2-2*xyz@xyz.T))
np.fill_diagonal(dist,np.inf)
W=1/np.maximum(dist,1e-9)
W/=W.sum(1,keepdims=True)
def moran(z):
    z=np.asarray(z,float); z=z-z.mean()
    return float(len(z)/W.sum()*(z@W@z)/(z@z))
def pvalue(z):
    rng=np.random.default_rng(20261215); obs=moran(z)
    q=np.array([moran(rng.permutation(z)) for _ in range(9999)])
    return obs,float((np.abs(q)>=abs(obs)).mean())
rows=[]
for a in ["10_14","15_19","20_24"]:
  f=pd.read_csv(PACKAGE_ROOT/"data_processed/original_predictions"/f"predictions_{a}_daly_v1.csv")
  f=f[f.year>=2020].copy(); f["resid"]=f.target_daly_rate_log1p-f.pred_log_scale
  r=f.groupby("location_id").resid.mean().to_frame().join(geo[["lat","lon"]],how="inner")
  for label,z in [("v1",r.resid)]:
    i,p=pvalue(z.to_numpy());rows.append(dict(age=a,model=label,n=len(z),moran_i=i,p_perm=p))
    # residual after removing longitude/latitude linear trend, a sensitivity control.
    X=np.c_[np.ones(len(r)),r.lat,r.lon]; b=np.linalg.lstsq(X,z.to_numpy(),rcond=None)[0]; zz=z.to_numpy()-X@b
    ii,pp=pvalue(zz);rows.append(dict(age=a,model="v1_residual_after_latlon",n=len(z),moran_i=ii,p_perm=pp))
pd.DataFrame(rows).to_csv(P/"moran_original.csv",index=False)
print(pd.DataFrame(rows).to_string(index=False))
