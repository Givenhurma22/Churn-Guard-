# Evaluasi eksternal ChurnGuard: (1) model Telco pada data prediksi berlabel, (2) pembanding dataset Iran.
# Jalankan: python analisis_eksternal.py data-latih_Telco-Customer-Churn.csv data-prediksi_customer_churn.csv Customer-Churn-Iran-tanpa-duplikat.csv
# Keluaran: ext.json (angka yang dipakai pada artikel).
import sys, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, RepeatedStratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc, brier_score_loss as bs
NUM=["tenure","MonthlyCharges","TotalCharges"]
def clean(d):
    df=d.copy(); df["TotalCharges"]=pd.to_numeric(df["TotalCharges"],errors="coerce").fillna(0.0)
    df=df.drop(columns="customerID").replace({"No internet service":"No","No phone service":"No"})
    df["SeniorCitizen"]=df["SeniorCitizen"].astype(str); y=(df.pop("Churn")=="Yes").astype(int)
    return df.drop(columns="gender"),y
def pipe(CAT):
    return Pipeline([("p",ColumnTransformer([("n",StandardScaler(),NUM),("c",OneHotEncoder(handle_unknown="ignore",drop="if_binary"),CAT)])),("m",LogisticRegression(C=1,max_iter=3000))])
tr=pd.read_csv(sys.argv[1]); pr=pd.read_csv(sys.argv[2])
X,y=clean(tr); CAT=[c for c in X.columns if c not in NUM]
m=pipe(CAT).fit(X,y)
R={}
def ev(Xp,yp,name):
    p=m.predict_proba(Xp)[:,1]; o={'n':len(yp),'prev':float(yp.mean()),'pr':ap(yp,p),'roc':auc(yp,p),'brier':bs(yp,p),'brier_prev':bs(yp,np.full(len(yp),yp.mean())),'mean_pred':float(p.mean())}
    for t in (0.17,0.5):
        h=p>=t; tp=int(((yp==1)&h).sum()); fp=int(((yp==0)&h).sum()); fn=int(((yp==1)&~h).sum()); tn=int(((yp==0)&~h).sum())
        o[f't{t}']={'tp':tp,'fp':fp,'fn':fn,'tn':tn,'recall':tp/(tp+fn),'prec':tp/max(tp+fp,1),'flag':h.mean(),'acc':(tp+tn)/len(yp),'cost':5*fn+fp}
    # ambang optimal pada data ini (oracle)
    grid=np.round(np.arange(0.02,0.95,0.01),2); c=[5*((yp==1)&(p<t)).sum()+((yp==0)&(p>=t)).sum() for t in grid]; o['oracle_t']=float(grid[int(np.argmin(c))]); o['oracle_cost']=int(min(c))
    # kapasitas 20%
    k=int(0.2*len(p)); idx=np.argsort(-p)[:k]; o['rec20']=float(yp.values[idx].sum()/yp.sum()); o['prec20']=float(yp.values[idx].mean())
    return o
Xp,yp=clean(pr); R['pred_asli']=ev(Xp,yp,'asli')
prd=pr.drop_duplicates(); Xd,yd=clean(prd); R['pred_dedup']=ev(Xd,yd,'dedup')
print(json.dumps(R,indent=1,default=float)[:3500])
# hasil per kontrak pada pred
# ---------------- Iran
ir=pd.read_csv(sys.argv[3]); yi=ir.pop('Churn'); 
Xtr,Xte,ytr,yte=train_test_split(ir,yi,test_size=0.2,stratify=yi,random_state=42)
def mk(a): 
    if a=='LR': return Pipeline([('s',StandardScaler()),('m',LogisticRegression(C=1,max_iter=3000))])
    if a=='RF': return RandomForestClassifier(n_estimators=300,min_samples_leaf=3,random_state=42,n_jobs=-1)
    return HistGradientBoostingClassifier(max_depth=4,learning_rate=0.05,max_iter=200,random_state=42)
I={'n':len(ir),'prev':float(yi.mean()),'ntr':len(Xtr),'nte':len(Xte),'nchurn_te':int(yte.sum())}
cv=RepeatedStratifiedKFold(n_splits=5,n_repeats=3,random_state=42)
for a in ('LR','RF','HGB'):
    s=cross_validate(mk(a),Xtr,ytr,cv=cv,scoring=['average_precision','roc_auc'])
    mm=mk(a).fit(Xtr,ytr); p=mm.predict_proba(Xte)[:,1]
    I[a]={'cv_pr':float(s['test_average_precision'].mean()),'cv_pr_sd':float(s['test_average_precision'].std()),'cv_roc':float(s['test_roc_auc'].mean()),'te_pr':ap(yte,p),'te_roc':auc(yte,p)}
    if a=='LR': plr=p; mlr=mm
# threshold 5:1 via OOF on train for LR
oof=cross_val_predict(mk('LR'),Xtr,ytr,cv=StratifiedKFold(5,shuffle=True,random_state=42),method='predict_proba')[:,1]
grid=np.round(np.arange(0.02,0.95,0.01),2); c=[5*((ytr==1)&(oof<t)).sum()+((ytr==0)&(oof>=t)).sum() for t in grid]; t5=float(grid[int(np.argmin(c))])
def cm(p,t):
    h=p>=t; tp=int(((yte==1)&h).sum()); fp=int(((yte==0)&h).sum()); fn=int(((yte==1)&~h).sum()); tn=int(((yte==0)&~h).sum())
    return {'tp':tp,'fp':fp,'fn':fn,'tn':tn,'recall':tp/(tp+fn),'prec':tp/max(tp+fp,1),'flag':float(h.mean()),'acc':(tp+tn)/len(yte),'cost':5*fn+fp}
I['t5']=t5; I['cm_t5']=cm(plr,t5); I['cm_050']=cm(plr,0.5); I['brier']=bs(yte,plr); I['brier_prev']=bs(yte,np.full(len(yte),ytr.mean()))
I['rule_complains']={'pr':ap(yte,Xte['Complains']),'recall':float(((Xte['Complains']==1)&(yte==1)).sum()/yte.sum()),'prec':float(yte[Xte['Complains']==1].mean()),'flag':float((Xte['Complains']==1).mean())}
coef=dict(zip(ir.columns,mlr.named_steps['m'].coef_[0])); I['coef']=coef
print(json.dumps(I,indent=1,default=float))
json.dump({'R':R,'I':I},open('ext.json','w'),default=float)
