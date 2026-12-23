"""CPU re-estimation of the submitted GANN and SEI model families."""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[v]='1'
from pathlib import Path
import sys,time,copy
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import numpy as np
import torch
from torch import nn
from deep_daly_model import LegacyGroupAttentionRegressor,GroupAttentionRegressor
torch.set_num_threads(1)
P=Path(__file__).resolve().parent
PACKAGE_ROOT=P.parents[1]
C=P/'cache'
C.mkdir(exist_ok=True)
ages=['10_14','15_19','20_24']
groups={'individual':['bmi','bullying'],'violence':['csa','ipv'],'environment':['pm25'],'socioeconomic':['sdi','education','internet','unemployment']}
wdi=groups['socioeconomic'][1:]
eco=sum(groups.values(),[])
rename=dict(zip([k+'_val' for k in eco[:5]]+['education_public_expenditure_gdp_percent','internet_users_percent_of_population','youth_unemployment_rate'],eco[:5]+wdi))
def panel(a):
    d=pd.read_csv(Path(os.environ.get('PANELS',PACKAGE_ROOT/'data_processed/panels'))/f'analysis_{a}_daly.csv').rename(columns=rename)
    d=d.sort_values(['location_id','year']).reset_index(drop=True)
    assert len(d)==6936 and not d.duplicated(['location_id','year']).any()
    return d

def geography():
    g=pd.read_csv(PACKAGE_ROOT/'data_processed/geo.csv').set_index('location_id').sort_index()
    lat,lon=np.deg2rad(g[['lat','lon']].to_numpy()).T
    return pd.DataFrame(np.c_[np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)],index=g.index,columns=['east','north','polar'])
def folds(d):
    # Continental groups by GBD location key for balancing only.
    s=d[d.year<=2016].groupby('location_id').sdi.mean().sort_index()
    r=({i:'Asia' for i in [6,7,8,10,11,12,13,14,15,16,17,18,19,20,33,34,35,36,37,38,39,40,41,66,67,68,69,77,85,140,142,143,144,145,146,149,150,151,152,153,155,156,157,160,161,162,163,164,165]})
    r.update({i:'Oceania' for i in [22,23,24,25,26,27,28,29,30,71,72,298,320,351,369,374,376,380,413,416]})
    r.update({i:'Americas' for i in list(range(97,137))+[305,349,385,393,422]})
    r.update({i:'Europe' for i in list(range(43,64))+[74,75,76]+list(range(78,85))+list(range(86,96))+[367,396]})
    tab=pd.DataFrame({'region':[r.get(i,'Africa') for i in s.index],'sdi5':pd.qcut(s,5,labels=False)+1},index=s.index)
    rng=np.random.default_rng(42)
    order=[]
    for _,z in tab.groupby(['region','sdi5']):
        order.extend(rng.permutation(z.index))
    tab.loc[order,'fold']=np.arange(len(tab))%5+1
    return tab.astype({'fold':int})
def weight(x,ref):
    sim=x.values@ref.values.T
    sim[x.index.to_numpy()[:,None]==ref.index.to_numpy()[None,:]]=-np.inf
    w=np.zeros_like(sim)
    np.put_along_axis(w,(-sim).argsort(axis=1)[:,:5],.2,axis=1)
    return w

def dataset(age,case):
    d=panel(age)
    lo=2000 if case=='recent' else 1990
    end={'old1':2009,'old2':2014,'old3':2019}.get(case,2023)
    cutoff=end-(5 if case.startswith('old') else 4)
    d=d[d.year.between(lo,end)].reset_index(drop=True)
    cv=case.startswith(('fold','space'))
    if cv:
        h=d.location_id.isin(folds(d).query('fold=='+case[-1]).index)
    else:
        h=pd.Series(False,index=d.index)
    tr=(d.year<=cutoff-3)&~h
    va=d.year.between(cutoff-2,cutoff)&~h
    te=(d.year>cutoff)&(h if cv else ~h)
    gs={g:[k for k in cols if d.loc[tr,k].notna().any()] for g,cols in groups.items()}
    if case=='drop':gs['socioeconomic']=['sdi','internet']
    if case=='remove':
        gs['individual']=['bmi']
        gs['violence']=[]
    if case=='context':gs={}
    gs={k:v for k,v in gs.items() if v}
    cols=sum(gs.values(),[])
    x=d[cols].copy()
    z=(x-x[tr].mean())/x[tr].std().replace(0,1)
    if case=='history':
        q=np.quantile(d.loc[tr,'sdi'],[.2,.4,.6,.8])
        strata=pd.Series(np.searchsorted(q,d.sdi))
        for k in wdi:
            m=z.loc[tr,k].groupby(strata[tr]).median()
            z[k]=z[k].groupby(d.location_id).ffill().fillna(strata.map(m))
    if case in ['knn','iter']:
        from sklearn.experimental import enable_iterative_imputer
        from sklearn.impute import KNNImputer,IterativeImputer
        imp=KNNImputer(n_neighbors=5) if case=='knn' else IterativeImputer(random_state=42,max_iter=20)
        imp.fit(z[tr])
        z=pd.DataFrame(imp.transform(z),columns=cols)
    if case=='flags':
        for k in wdi:
            z[k+'_miss']=x[k].isna().astype(float)
            gs['socioeconomic'].append(k+'_miss')
    z=z.fillna(0.)
    y=np.log1p(d.depression_val)
    off=np.zeros(len(d))
    if case=='within':
        z=z-z[tr].groupby(d.location_id[tr]).mean().loc[d.location_id].to_numpy()
        off=d.location_id.map(y[tr].groupby(d.location_id[tr]).mean()).to_numpy()
    if case.startswith('space'):
        geo=geography()
        ref=geo.loc[sorted(d.loc[tr,'location_id'].unique())]
        w=weight(geo,ref)
        lag=[]
        for _,ii in d.groupby('year').groups.items():
            v=z.loc[ii].set_axis(d.location_id.loc[ii])
            lag.append(pd.DataFrame(w@v.loc[ref.index].values,index=ii,columns=['lag_'+k for k in cols]))
        lag=pd.concat(lag).sort_index()
        g=geo.loc[d.location_id].reset_index(drop=True)
        extra=pd.concat([g,lag],axis=1)
        z=pd.concat([z,(extra-extra[tr].mean())/extra[tr].std().replace(0,1)],axis=1)
        gs['spatial']=list(extra)
    assert list(z.columns)==sum(gs.values(),[]) and np.isfinite(z.to_numpy()).all()
    useid=not cv and case not in ['noid','within','none']
    useyr=case!='none'
    vocab={k:i+1 for i,k in enumerate(sorted(d.location_id[tr].unique()))} if useid else {}
    t=np.column_stack((z.to_numpy(),d.location_id.map(vocab).fillna(0),d.year if useyr else np.full(len(d),lo)))
    inputs=torch.tensor(t,dtype=torch.float32)
    target=torch.tensor(y.to_numpy()-off,dtype=torch.float32)
    cfg=dict(groups=gs,locations=len(vocab),year_min=lo,year_max=end,useyr=useyr,case=case)
    return cfg,inputs,target,off,d,[np.flatnonzero(mask) for mask in [tr,va,te]]

class V1(LegacyGroupAttentionRegressor):
    def __init__(self,cfg):
        super().__init__({k:len(v) for k,v in cfg['groups'].items()},128,.15,cfg['locations'],cfg['year_min'],cfg['year_max'])
        if not cfg['locations']:self.location_emb=None
        if not cfg['useyr']:self.year_mlp=None
    def forward(self,x,loc,year):
        if self.group_names:
            stack=torch.stack([self.group_encoders[k](x[:,s]) for k,s in self.group_slices],1)
            att=self.attn(stack).softmax(1)
            g=(stack*att).sum(1)
        else:
            g=x.new_zeros((len(year),128))
            att=x.new_zeros((len(year),0,1))
        h=g
        if self.location_emb is not None:h=h+self.location_emb(loc)
        if self.year_mlp is not None:h=h+self.year_mlp(((year-self.year_min)/(self.year_max-self.year_min))[:,None])
        o=self.head(torch.cat([g,h],1))
        return o[:,0],o[:,1].clamp(-6,6),att.squeeze(-1)

def model(c):
    if c['case']=='v2':
        return GroupAttentionRegressor({k:len(v) for k,v in c['groups'].items()},96,.15,c['locations'],c['year_min'],c['year_max'])
    return V1(c)
def forward(m,x):
    return m(x[:,:-2],x[:,-2].long(),x[:,-1])
def name(age,case,seed):
    return f'{age}_{case}_{seed}'
def fit(task):
    age,case,seed=task
    path=C/(name(*task)+'.pt')
    if path.exists():return 'cached '+path.stem
    start=time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    c,x,y,off,d,(tr,va,te)=dataset(age,case)
    m=model(c)
    opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=1e-5,foreach=True)
    # loss = NLL - coef * H. Positive coef is entropy maximization.
    # "positive" therefore uses coef=-0.01 to reproduce the submitted +lambda*H.
    coef={'plus':.01,'zero':0,'context':0,'positive':-.01}.get(case,-.01)
    rng=torch.Generator().manual_seed(seed)
    best=float('inf')
    hist=[]
    for epoch in range(1,121):
        m.train()
        for idx in torch.tensor(tr)[torch.randperm(len(tr),generator=rng)].split(128):
            mu,lv,a=forward(m,x[idx])
            loss=.5*(lv+(y[idx]-mu).square()*torch.exp(-lv)).mean()
            if coef:loss=loss-coef*(a*a.clamp_min(1e-8).log()).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(),1.)
            opt.step()
        m.eval()
        with torch.no_grad():
            rmse=(forward(m,x[va])[0]-y[va]).square().mean().sqrt().item()
        hist.append(rmse)
        if rmse<best:
            best=rmse
            state=copy.deepcopy(m.state_dict())
            at=epoch
        if epoch-at>=15:break
    torch.save(dict(state=state,hist=hist,best=at,coef=coef,config=c),path.with_suffix('.tmp'))
    path.with_suffix('.tmp').replace(path)
    return f'{path.stem} best {at}/{epoch} val {best:.5f} in {time.time()-start:.1f}s'
def tasks():
    cases=['base','v2','plus','zero','positive','context','noid','within','none','flags','history','iter','knn','drop','recent','old1','old2','old3','remove']
    cases += [p+str(i) for i in range(1,6) for p in ['fold','space']]
    return [(a,k,42) for k in cases for a in ages]+[(a,'base',s) for s in range(43,47) for a in ages]
if __name__=='__main__':
    from concurrent.futures import as_completed
    with ProcessPoolExecutor(max_workers=int(sys.argv[1]) if len(sys.argv)>1 else 3) as pool:
        fs=[pool.submit(fit,t) for t in tasks()]
        for i,f in enumerate(as_completed(fs)):
            print(i+1,f.result(),flush=True)
