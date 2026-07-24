"""Capacity ladder on NSL-KDD held-out split: does higher model capacity help?
Writes capacity_ladder.json. Trains low->high capacity single models, scores KDDTest+ once."""
import json, time
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, recall_score
from nsl_kdd_loader import load_nsl_kdd
SEED=42
Xtr0,ytr0,Xte0,yte,fam,feat=load_nsl_kdd()
sc=StandardScaler().fit(Xtr0); Xtr_f=sc.transform(Xtr0); Xte=sc.transform(Xte0)
Xtr,Xv,ytr,yv=train_test_split(Xtr_f,ytr0,test_size=0.2,random_state=SEED,stratify=ytr0)
def run(name,m):
    m.fit(Xtr,ytr); return {"model":name,"val_f1":f1_score(yv,m.predict(Xv)),
        "test_f1":f1_score(yte,m.predict(Xte)),"test_recall":recall_score(yte,m.predict(Xte))}
rows=[run("Logistic regression",LogisticRegression(max_iter=400)),
      run("Random Forest (200, d30)",RandomForestClassifier(n_estimators=200,max_depth=30,n_jobs=-1,random_state=SEED,class_weight="balanced")),
      run("Gradient boosting (200, d6)",HistGradientBoostingClassifier(max_iter=200,max_depth=6,learning_rate=0.1,random_state=SEED)),
      run("Gradient boosting (500, d10)",HistGradientBoostingClassifier(max_iter=500,max_depth=10,learning_rate=0.05,l2_regularization=1.0,random_state=SEED)),
      run("MLP (256-128)",MLPClassifier(hidden_layer_sizes=(256,128),max_iter=60,random_state=SEED,early_stopping=True))]
json.dump(rows,open("capacity_ladder.json","w"),indent=2)
for r in rows: print(f"{r['model']:30s} test_F1={r['test_f1']:.3f} recall={r['test_recall']:.3f}")
