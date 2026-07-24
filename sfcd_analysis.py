"""SFCD: support-novelty (density) and frequency controls on NSL-KDD. Writes sfcd_analysis.json."""
import numpy as np, json, pathlib
from scipy import stats as sps
from sklearn.ensemble import RandomForestClassifier, IsolationForest, HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from nsl_kdd_loader import load_nsl_kdd

trainfam={}
for line in open('data/KDDTrain+.txt'):
    p=line.strip().split(',')
    if len(p)>=42 and p[-2]!='normal': trainfam[p[-2]]=trainfam.get(p[-2],0)+1

Xtr0,ytr0,Xte0,yte,fam_te,feat=load_nsl_kdd()
sc=StandardScaler().fit(Xtr0); Xtr_f=sc.transform(Xtr0); Xte=sc.transform(Xte0)
Xtr,Xv,ytr,yv=train_test_split(Xtr_f,ytr0,test_size=0.2,random_state=42,stratify=ytr0)
rf=RandomForestClassifier(n_estimators=200,max_depth=30,n_jobs=-1,random_state=42,class_weight="balanced").fit(Xtr,ytr)
iso=IsolationForest(n_estimators=200,contamination=float(ytr.mean()),random_state=42,n_jobs=-1).fit(Xtr)
gb=HistGradientBoostingClassifier(max_iter=200,max_depth=6,learning_rate=0.1,random_state=42).fit(Xtr,ytr)
it=-iso.score_samples(Xtr); lo,hi=it.min(),it.max()
inorm=lambda X:np.clip((-iso.score_samples(X)-lo)/(hi-lo),0,1)
ens=(0.5*rf.predict_proba(Xte)[:,1]+0.1*inorm(Xte)+0.4*gb.predict_proba(Xte)[:,1]>0.5).astype(int)
fam_te=np.array(fam_te); attack=yte==1
pca=PCA(n_components=20,random_state=42).fit(Xtr)
nn=NearestNeighbors(n_neighbors=10,n_jobs=-1).fit(pca.transform(Xtr))
dtr,_=nn.kneighbors(pca.transform(Xtr)); dte,_=nn.kneighbors(pca.transform(Xte))
tau=np.percentile(dtr.mean(1),95); nov=dte.mean(1)
rc=lambda m:(int((ens[m]==1).sum())/int(m.sum()) if m.sum() else float('nan'))
S_novel=rc(attack&(nov>tau)); S_in=rc(attack&(nov<=tau))
pb_r,pb_p=sps.pointbiserialr((ens[attack]==1).astype(int),nov[attack])
seen=[f for f in set(fam_te[attack]) if trainfam.get(f,0)>0]; med=np.median([trainfam[f] for f in seen])
F_hi=rc(attack&np.isin(fam_te,[f for f in seen if trainfam[f]>=med]))
F_lo=rc(attack&np.isin(fam_te,[f for f in seen if trainfam[f]<med]))
inl=attack&(nov<=tau); fin=[f for f in set(fam_te[inl]) if trainfam.get(f,0)>0]; med2=np.median([trainfam[f] for f in fin])
Fd_hi=rc(inl&np.isin(fam_te,[f for f in fin if trainfam[f]>=med2])); Fd_lo=rc(inl&np.isin(fam_te,[f for f in fin if trainfam[f]<med2]))
out={'support_novelty':{'tau_pct95':float(tau),'novel_recall':S_novel,'inlier_recall':S_in,
      'pointbiserial':float(pb_r),'p':float(pb_p)},
     'frequency_among_seen':{'median':float(med),'hi':F_hi,'lo':F_lo},
     'frequency_density_held':{'hi':Fd_hi,'lo':Fd_lo}}
pathlib.Path('sfcd_analysis.json').write_text(json.dumps(out,indent=2)); print(json.dumps(out,indent=2))
