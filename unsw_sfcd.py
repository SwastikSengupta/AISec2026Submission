"""SFCD external validation on UNSW-NB15. Writes unsw_sfcd.json and UNSW figures.
Same framework as NSL-KDD: train ensemble on official training-set, score testing-set once,
compute decomposition vector (C, S, F) plus calibration (ECE). Novelty is density-based
(kNN distance to training support), which is necessary here because UNSW shares all attack
categories between train and test (no label-absent novelty)."""
import numpy as np, pandas as pd, json, pathlib
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import stats as sps
from sklearn.ensemble import RandomForestClassifier, IsolationForest, HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, recall_score, precision_score, accuracy_score, roc_auc_score
from math import comb

SEED=42; np.random.seed(SEED)
tr=pd.read_csv("data_unsw/train.csv"); te=pd.read_csv("data_unsw/test.csv")
for d in (tr,te): d.columns=[c.strip().lstrip("\ufeff") for c in d.columns]
fam_tr=tr["attack_cat"].fillna("Normal").values; fam_te=te["attack_cat"].fillna("Normal").values
ytr=tr["label"].astype(int).values; yte=te["label"].astype(int).values
drop=["id","label","attack_cat"]
Xtr_raw=tr.drop(columns=[c for c in drop if c in tr.columns])
Xte_raw=te.drop(columns=[c for c in drop if c in te.columns])
# joint one-hot of categoricals
cat=["proto","service","state"]
ntr=len(Xtr_raw)
both=pd.concat([Xtr_raw,Xte_raw],axis=0)
both=pd.get_dummies(both,columns=[c for c in cat if c in both.columns],dummy_na=False)
both=both.apply(pd.to_numeric,errors="coerce").fillna(0.0)
Xtr_full=both.iloc[:ntr].values.astype(float); Xte=both.iloc[ntr:].values.astype(float)
print(f"UNSW encoded: train {Xtr_full.shape}, test {Xte.shape}")
print(f"train attack rate {ytr.mean():.3f}, test attack rate {yte.mean():.3f}")

sc=StandardScaler().fit(Xtr_full); Xtr_full=sc.transform(Xtr_full); Xte=sc.transform(Xte)
Xtr,Xv,ytr_,yv=train_test_split(Xtr_full,ytr,test_size=0.2,random_state=SEED,stratify=ytr)

rf=RandomForestClassifier(n_estimators=200,max_depth=30,n_jobs=-1,random_state=SEED,class_weight="balanced").fit(Xtr,ytr_)
iso=IsolationForest(n_estimators=200,contamination=min(0.5,float(ytr_.mean())),random_state=SEED,n_jobs=-1).fit(Xtr)
gb=HistGradientBoostingClassifier(max_iter=200,max_depth=6,learning_rate=0.1,random_state=SEED).fit(Xtr,ytr_)
it=-iso.score_samples(Xtr); lo,hi=it.min(),it.max(); inorm=lambda X:np.clip((-iso.score_samples(X)-lo)/(hi-lo),0,1)

rfp_v,gbp_v,isp_v=rf.predict_proba(Xv)[:,1],gb.predict_proba(Xv)[:,1],inorm(Xv)
# small weight grid search on validation
best=None
for wr in [0.34,0.4,0.5,0.6]:
  for wi in [0.1,0.2,0.33]:
    wg=1-wr-wi
    if wg<=0: continue
    f=f1_score(yv,(wr*rfp_v+wi*isp_v+wg*gbp_v>0.5).astype(int))
    if best is None or f>best[0]: best=(f,wr,wi,round(wg,2))
_,wr,wi,wg=best
rfp,gbp,isp=rf.predict_proba(Xte)[:,1],gb.predict_proba(Xte)[:,1],inorm(Xte)
ep=wr*rfp+wi*isp+wg*gbp
ens=(ep>0.5).astype(int); gbpred=(gbp>0.5).astype(int)
print(f"weights RF={wr} IF={wi} GB={wg}")

def ece(y,p,bins=10):
    edges=np.linspace(0,1,bins+1); e=0.0
    for i in range(bins):
        m=(p>=edges[i])&(p<edges[i+1] if i<bins-1 else p<=edges[i+1])
        if m.sum()==0: continue
        e+=abs(p[m].mean()-y[m].mean())*m.sum()/len(y)
    return e

metrics=dict(f1=f1_score(yte,ens),recall=recall_score(yte,ens),precision=precision_score(yte,ens),
             accuracy=accuracy_score(yte,ens),auc=roc_auc_score(yte,ep),
             ece_ensemble=ece(yte,ep),ece_gb=ece(yte,gbp))
# Capacity
C=f1_score(yte,gbpred)-f1_score(yte,ens)
# McNemar ens vs gb
ca,cb=(ens==yte),(gbpred==yte); n01=int((ca&~cb).sum()); n10=int((~ca&cb).sum()); nd=n01+n10
p_mc=float(sps.binomtest(min(n01,n10),nd,0.5).pvalue) if nd else 1.0
chi2=(abs(n01-n10)-1)**2/nd if nd else 0.0

# Support-novelty (density)
pca=PCA(n_components=20,random_state=SEED).fit(Xtr)
nn=NearestNeighbors(n_neighbors=10,n_jobs=-1).fit(pca.transform(Xtr))
dtr,_=nn.kneighbors(pca.transform(Xtr)); dte,_=nn.kneighbors(pca.transform(Xte))
tau=np.percentile(dtr.mean(1),95); nov=dte.mean(1)
attack=yte==1; fam_te=np.array(fam_te)
rc=lambda m:(int((ens[m]==1).sum())/int(m.sum()) if m.sum() else float('nan'))
S_nov=rc(attack&(nov>tau)); S_in=rc(attack&(nov<=tau))
pb_r,pb_p=sps.pointbiserialr((ens[attack]==1).astype(int),nov[attack])
S=S_in-S_nov

# Frequency among seen (all UNSW families seen), density-held
famcount={f:int((fam_tr==f).sum()) for f in set(fam_tr) if f!="Normal"}
seen=[f for f in set(fam_te[attack]) if famcount.get(f,0)>0]
med=np.median([famcount[f] for f in seen])
F_hi_all=rc(attack&np.isin(fam_te,[f for f in seen if famcount[f]>=med]))
F_lo_all=rc(attack&np.isin(fam_te,[f for f in seen if famcount[f]<med]))
inl=attack&(nov<=tau); fin=[f for f in set(fam_te[inl]) if famcount.get(f,0)>0]; med2=np.median([famcount[f] for f in fin])
F_hi=rc(inl&np.isin(fam_te,[f for f in fin if famcount[f]>=med2])); F_lo=rc(inl&np.isin(fam_te,[f for f in fin if famcount[f]<med2]))
F=F_hi-F_lo
# spearman log-train-count vs recall among seen
sp_x=np.log10([famcount[f] for f in seen]); sp_y=[rc(attack&(fam_te==f)) for f in seen]
rho,rho_p=sps.spearmanr(sp_x,sp_y)

perfam={f:{"train":famcount.get(f,0),"test":int(((fam_te==f)&attack).sum()),"recall":rc(attack&(fam_te==f))} for f in seen}

out={"dataset":"UNSW-NB15","train_n":int(len(ytr)),"test_n":int(len(yte)),
 "train_attack_rate":float(ytr.mean()),"test_attack_rate":float(yte.mean()),
 "weights":{"rf":wr,"if":wi,"gb":wg},"metrics":{k:float(v) for k,v in metrics.items()},
 "decomposition":{"C":float(C),"S":float(S),"F":float(F),
   "S_inlier":float(S_in),"S_novel":float(S_nov),"pointbiserial_novelty":float(pb_r),"pb_p":float(pb_p),
   "F_hi_densityheld":float(F_hi),"F_lo_densityheld":float(F_lo),
   "F_hi_allseen":float(F_hi_all),"F_lo_allseen":float(F_lo_all),
   "spearman_logfreq_recall":float(rho),"spearman_p":float(rho_p)},
 "mcnemar_ens_vs_gb":{"n01":n01,"n10":n10,"chi2":float(chi2),"p":float(p_mc)},
 "per_family":perfam}
pathlib.Path("unsw_sfcd.json").write_text(json.dumps(out,indent=2))

print("\n=== UNSW-NB15 SFCD ===")
print(f"ensemble: F1={metrics['f1']:.3f} recall={metrics['recall']:.3f} precision={metrics['precision']:.3f} AUC={metrics['auc']:.3f} ECE={metrics['ece_ensemble']:.3f}")
print(f"C (capacity, gb-ens) = {C:+.3f}   McNemar chi2={chi2:.2f} p={p_mc:.2e} (n01={n01},n10={n10})")
print(f"S (support-novelty)  = {S:.3f}   (inlier {S_in:.3f} vs novel {S_nov:.3f}; point-biserial {pb_r:.3f} p={pb_p:.1e})")
print(f"F (freq, density-held)= {F:.3f}  (hi {F_hi:.3f} vs lo {F_lo:.3f}); Spearman(logfreq,recall)={rho:.3f} p={rho_p:.3f}")
print("per-family recall:")
for f,v in sorted(perfam.items(),key=lambda kv:-kv[1]['train']):
    print(f"  {f:16s} train={v['train']:6d} test={v['test']:6d} recall={v['recall']:.3f}")

# figures
BLUE,RED,GREY="#1f4e79","#c0392b","#9aa0a6"
fams=sorted(perfam.items(),key=lambda kv:kv[1]['train'])
fig,ax=plt.subplots(figsize=(6.6,4))
xs=np.log10([v['train'] for _,v in fams]); ys=[v['recall'] for _,v in fams]
ax.scatter(xs,ys,s=[max(25,min(400,v['test']/80)) for _,v in fams],c=BLUE,alpha=.75,edgecolor='w')
for (f,v),x,y in zip(fams,xs,ys): ax.annotate(f,(x,y),fontsize=7,xytext=(3,3),textcoords='offset points')
ax.set_xlabel("Training frequency of attack family (log10 count)"); ax.set_ylabel("Test recall (ensemble)")
ax.set_title("UNSW-NB15: recall vs training frequency"); ax.set_ylim(-0.05,1.05)
ax.annotate(f"Spearman rho = {rho:.2f}",xy=(0.05,0.92),xycoords='axes fraction',fontsize=9,color=BLUE)
plt.tight_layout(); plt.savefig("figures/unsw_recall_vs_frequency.png",dpi=160); plt.close()
print("\nwrote unsw_sfcd.json and figures/unsw_recall_vs_frequency.png")
