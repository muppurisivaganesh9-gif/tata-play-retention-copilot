"""Part C: subscriber segmentation, spend prediction and revenue-at-risk ranking."""
from pathlib import Path
import json
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.model_selection import train_test_split,GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression,Ridge,Lasso
from sklearn.metrics import r2_score,mean_absolute_error,mean_squared_error
from joblib import dump
ROOT=Path(__file__).resolve().parent

def run():
    """Fit K-means and spend regressors, then write segment and priority outputs."""
    out=ROOT/'outputs'; s=pd.read_csv(ROOT/'data/clean/subscribers.csv'); scores=pd.read_csv(out/'test_scores.csv')
    cols=['tenure_months','hours_watched_per_week','monthly_recharge_inr']; scaler=StandardScaler(); Z=scaler.fit_transform(s[cols])
    models={}; print('KMEANS')
    for k in range(2,9):
        km=KMeans(n_clusters=k,n_init=10,random_state=42).fit(Z); models[k]=km; print(k,round(km.inertia_,1),round(silhouette_score(Z,km.labels_),3))
    k=4; km=models[k]; s['segment_id']=km.labels_
    prof=s.groupby('segment_id').agg(size=('subscriber_id','size'),mean_tenure=('tenure_months','mean'),mean_hours=('hours_watched_per_week','mean'),mean_recharge=('monthly_recharge_inr','mean'),churn_rate=('churned','mean')).reset_index()
    at_risk=int(prof.loc[prof.churn_rate.idxmax(),'segment_id']); premium=int(prof.loc[prof.mean_recharge.idxmax(),'segment_id'])
    names={}
    for _,row in prof.iterrows():
        sid=int(row.segment_id)
        if sid==at_risk: names[sid]='At-Risk Newcomers'
        elif sid==premium: names[sid]='Premium Loyalists'
        elif row.mean_hours>=s.hours_watched_per_week.median(): names[sid]='Engaged Viewers'
        else: names[sid]='Value Seekers'
    s['segment_name']=s.segment_id.map(names)
    s[['subscriber_id','segment_id','segment_name']].to_csv(out/'segments.csv',index=False)
    print('SEGMENTS',prof.to_dict('records'),'NAMES',names)
    point=np.array([[4,15,520]]); zp=scaler.transform(point); distances=np.linalg.norm(km.cluster_centers_-zp,axis=1); nearest=int(np.argmin(distances)); print('NEW_SUBSCRIBER',{'distances':distances.tolist(),'nearest':nearest,'predict':int(km.predict(zp)[0]),'name':names[nearest]})
    corr=s[['hours_watched_per_week','hd_hours_per_week','sports_hours_per_week','channels_watched']].corr(); print('CORRELATION\n',corr.to_string())
    stay=s[s.churned==0].copy(); feats=['monthly_recharge_inr','tenure_months','hours_watched_per_week','hd_hours_per_week','sports_hours_per_week','channels_watched','support_calls_90d']; X=stay[feats]; y=stay.next_cycle_recharge_inr
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42)
    for name,est in [('Linear',LinearRegression()),('Ridge',Ridge()),('Lasso',Lasso(max_iter=10000))]:
        pipe=Pipeline([('scale',StandardScaler()),('model',est)])
        if name in ['Ridge','Lasso']:
            gs=GridSearchCV(pipe,{'model__alpha':[.001,.01,.1,.5,1,2,3,10,30,100]},cv=5,scoring='r2',n_jobs=-1); gs.fit(Xtr,ytr); pipe=gs.best_estimator_; print(name,'alpha',gs.best_params_,'cv_r2',gs.best_score_)
        else: pipe.fit(Xtr,ytr)
        pr=pipe.predict(Xte); print(name,'test',r2_score(yte,pr),mean_absolute_error(yte,pr),mean_squared_error(yte,pr)**.5)
        if name=='Ridge': ridge=pipe; dump(pipe,out/'spend_model.joblib')
        if name=='Lasso': print('LASSO_ZERO',[(f,float(c)) for f,c in zip(feats,pipe.named_steps['model'].coef_) if c==0])
    # coefficient stability
    lin_coefs=[]; ridge_coefs=[]
    for seed in range(5):
        sample=Xtr.sample(frac=.8,random_state=seed); yy=ytr.loc[sample.index]
        a=Pipeline([('scale',StandardScaler()),('model',LinearRegression())]).fit(sample,yy)
        b=Pipeline([('scale',StandardScaler()),('model',Ridge(alpha=30))]).fit(sample,yy)
        lin_coefs.append(a.named_steps['model'].coef_[feats.index('hours_watched_per_week')]); ridge_coefs.append(b.named_steps['model'].coef_[feats.index('hours_watched_per_week')])
    print('STABILITY population std',np.std(lin_coefs),np.std(ridge_coefs))
    # Score every Part B test subscriber, including churners, with the spend model.
    test=scores.merge(s[['subscriber_id','segment_name']],on='subscriber_id',how='left')
    original=s.set_index('subscriber_id')
    test_rows=original.loc[test.subscriber_id,feats]
    predicted=ridge.predict(test_rows)
    test['predicted_next_recharge_inr']=predicted
    test['revenue_at_risk_inr']=test.churn_probability*test.predicted_next_recharge_inr
    top=test.sort_values('revenue_at_risk_inr',ascending=False).head(15).copy()
    top[['subscriber_id','churn_probability','predicted_next_recharge_inr','revenue_at_risk_inr','segment_name','churned']].to_csv(out/'retention_priority.csv',index=False)
    print('PRIORITY',{'sum_risk':float(top.revenue_at_risk_inr.sum()),'actual_churned':int(top.churned.sum())})
if __name__=='__main__': run()
