"""SFCD decomposition stability across preprocessing/seed perturbations. Writes sfcd_stability.json."""
import numpy as np, json, pathlib
from sklearn.ensemble import RandomForestClassifier, IsolationForest, HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from nsl_kdd_loader import load_nsl_kdd
trainfam={}
for line in open('data/KDDTrain+.txt'):
    p=line.strip().split(',')
    if len(p)>=42 and p[-2]!='normal': trainfam[p[-2]]=trainfam.get(p[-2],0)+1
Xtr0,ytr0,Xte0,yte,fam_te,feat=load_nsl_kdd(); fam_te=np.array(fam_te); attack=yte==1
def run(scaler,seed,pcad):
    sc=scaler.fit(Xtr0); Xtr_f=sc.transform(Xtr0); Xte=sc.transform(Xte0)
    Xtr,Xv,ytr,yv=train_test_split(Xtr_f,ytr0,test_size=0.2,random_state=seed,stratify=ytr0)
    rf=RandomForestClassifier(n_estimators=200,max_depth=30,n_jobs=-1,random_state=seed,class_weight="balanced").fit(Xtr,ytr)
    iso=IsolationForest(n_estimators=200,contamination=float(ytr.mean()),random_state=seed,n_jobs=-1).fit(Xtr)
    gb=HistGradientBoostingClassifier(max_iter=200,max_depth=6,learning_rate=0.1,random_state=seed).fit(Xtr,ytr)
    it=-iso.score_samples(Xtr); lo,hi=it.min(),it.max(); inorm=lambda X:np.clip((-iso.score_samples(X)-lo)/(hi-lo),0,1)
    ens=(0.5*rf.predict_proba(Xte)[:,1]+0.1*inorm(Xte)+0.4*gb.predict_proba(Xte)[:,1]>0.5).astype(int)
    gbp=(gb.predict_proba(Xte)[:,1]>0.5).astype(int); C=f1_score(yte,gbp)-f1_score(yte,ens)
    pca=PCA(n_components=pcad,random_state=seed).fit(Xtr); nn=NearestNeighbors(n_neighbors=10,n_jobs=-1).fit(pca.transform(Xtr))
    dtr,_=nn.kneighbors(pca.transform(Xtr)); dte,_=nn.kneighbors(pca.transform(Xte)); tau=np.percentile(dtr.mean(1),95); nov=dte.mean(1)
    rc=lambda m:(int((ens[m]==1).sum())/int(m.sum()) if m.sum() else float('nan'))
    seen=[f for f in set(fam_te[attack]) if trainfam.get(f,0)>0]; med=np.median([trainfam[f] for f in seen])
    return dict(C=round(C,3),S_novel=round(rc(attack&(nov>tau)),3),S_inlier=round(rc(attack&(nov<=tau)),3),
                F_hi=round(rc(attack&np.isin(fam_te,[f for f in seen if trainfam[f]>=med])),3),
                F_lo=round(rc(attack&np.isin(fam_te,[f for f in seen if trainfam[f]<med])),3))
cfg={"standard_seed42_pca20":run(StandardScaler(),42,20),"minmax_seed42_pca20":run(MinMaxScaler(),42,20),
     "standard_seed7_pca30":run(StandardScaler(),7,30)}
pathlib.Path('sfcd_stability.json').write_text(json.dumps(cfg,indent=2)); print(json.dumps(cfg,indent=2))
