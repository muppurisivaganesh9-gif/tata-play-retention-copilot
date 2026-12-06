"""Part B: leakage-safe churn modelling and cost-based threshold selection."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split,StratifiedKFold,GridSearchCV
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from joblib import dump,load
from features import add_recharge_features,NUMERIC_FEATURES,CATEGORICAL_FEATURES,FEATURES
ROOT=Path(__file__).resolve().parent

def make_preprocessor(numeric=NUMERIC_FEATURES,categorical=CATEGORICAL_FEATURES):
    """Create the specified numeric and categorical preprocessing transformer."""
    return ColumnTransformer([('num',Pipeline([('imputer',SimpleImputer(strategy='median')),('scaler',StandardScaler())]),numeric),('cat',Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore'))]),categorical)])

def cost_at(y,p,t):
    """Return cost and confusion counts at a probability threshold."""
    pred=(np.asarray(p)>=t).astype(int); tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return int(1200*fn+300*fp),(int(tn),int(fp),int(fn),int(tp))

def run():
    """Train, tune, evaluate once on holdout test, and persist model and scores."""
    out=ROOT/'outputs'; out.mkdir(exist_ok=True)
    s=pd.read_csv(ROOT/'data/clean/subscribers.csv'); r=pd.read_csv(ROOT/'data/clean/recharges.csv')
    df=add_recharge_features(s,r); y=df.churned.astype(int); ids=df.subscriber_id
    X=df[FEATURES]
    X_temp,X_test,y_temp,y_test,ids_temp,ids_test=train_test_split(X,y,ids,test_size=.2,stratify=y,random_state=42)
    X_train,X_val,y_train,y_val,ids_train,ids_val=train_test_split(X_temp,y_temp,ids_temp,test_size=.25,stratify=y_temp,random_state=42)
    print('SPLITS',len(X_train),len(X_val),len(X_test),int(y_train.sum()),int(y_val.sum()),int(y_test.sum()))
    # Leakage demonstration: deliberately include only for this experiment.
    leak_num=NUMERIC_FEATURES+['next_cycle_recharge_inr']; leak_cat=CATEGORICAL_FEATURES+['closure_request_logged']
    leakX=df[FEATURES+['next_cycle_recharge_inr','closure_request_logged']]
    lx_t,lx_test,ly_t,ly_test=train_test_split(leakX,y,test_size=.2,stratify=y,random_state=42)
    lx_tr,lx_v,ly_tr,ly_v=train_test_split(lx_t,ly_t,test_size=.25,stratify=ly_t,random_state=42)
    lp=Pipeline([('prep',make_preprocessor(leak_num,leak_cat)),('model',RandomForestClassifier(n_estimators=100,random_state=42))]); lp.fit(lx_tr,ly_tr); lpred=lp.predict(lx_v)
    cleanp=Pipeline([('prep',make_preprocessor()),('model',RandomForestClassifier(n_estimators=100,random_state=42))]); cleanp.fit(X_train,y_train); cp=cleanp.predict(X_val)
    print('LEAKAGE',{'accuracy':accuracy_score(ly_v,lpred),'f1':f1_score(ly_v,lpred)},'NO_LEAKAGE',{'accuracy':accuracy_score(y_val,cp),'f1':f1_score(y_val,cp)})
    prep=make_preprocessor(); prep.fit(X_train)
    Xt=prep.transform(X_train); print('PREPROCESS',Xt.shape,'median_age',prep.named_transformers_['num'].named_steps['imputer'].statistics_[1], 'tenure scaler mean',prep.named_transformers_['num'].named_steps['scaler'].mean_[0],'full mean',X.tenure_months.mean(),'no_missing',not np.isnan(Xt.toarray() if hasattr(Xt,'toarray') else Xt).any())
    baseline=np.zeros(len(y_val),dtype=int); print('BASELINE',accuracy_score(y_val,baseline),f1_score(y_val,baseline))
    lr=Pipeline([('prep',make_preprocessor()),('model',LogisticRegression(max_iter=1000))]); lr.fit(X_train,y_train); lrp=lr.predict(X_val)
    print('LOGISTIC',accuracy_score(y_val,lrp),precision_score(y_val,lrp),recall_score(y_val,lrp),f1_score(y_val,lrp))
    for name,est in [('TREE',DecisionTreeClassifier(random_state=42)),('RF',RandomForestClassifier(n_estimators=100,random_state=42))]:
        pp=Pipeline([('prep',make_preprocessor()),('model',est)]); pp.fit(X_train,y_train); print(name,'train_acc',accuracy_score(y_train,pp.predict(X_train)),'val_f1',f1_score(y_val,pp.predict(X_val)))
    for d in range(1,11):
        pp=Pipeline([('prep',make_preprocessor()),('model',DecisionTreeClassifier(max_depth=d,random_state=42))]); pp.fit(X_train,y_train)
        print('TREE_DEPTH',d,accuracy_score(y_train,pp.predict(X_train)),f1_score(y_val,pp.predict(X_val)))
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    lrgrid=GridSearchCV(Pipeline([('prep',make_preprocessor()),('model',LogisticRegression(max_iter=1000))]),{'model__C':[.01,.1,1,10,100]},cv=cv,scoring='f1',n_jobs=-1); lrgrid.fit(X_train,y_train)
    rfgrid=GridSearchCV(Pipeline([('prep',make_preprocessor()),('model',RandomForestClassifier(random_state=42))]),{'model__n_estimators':[50,100,150],'model__max_depth':[3,4,5,6,8],'model__max_features':[3,4,5]},cv=cv,scoring='f1',n_jobs=-1); rfgrid.fit(X_train,y_train)
    print('GRID LR',lrgrid.best_params_,lrgrid.best_score_,lrgrid.cv_results_['std_test_score'][lrgrid.best_index_])
    print('GRID RF',rfgrid.best_params_,rfgrid.best_score_,rfgrid.cv_results_['std_test_score'][rfgrid.best_index_])
    candidates=[]
    for name,gs in [('random_forest',rfgrid),('logistic_regression',lrgrid)]:
        probs=gs.best_estimator_.predict_proba(X_val)[:,1]
        curve=[(cost_at(y_val,probs,t)[0],t) for t in np.round(np.arange(.10,.901,.05),2)]
        mincost,threshold=min(curve)
        candidates.append((mincost,name,gs.best_estimator_,threshold))
        print('THRESHOLD',name,'selected',threshold,'validation_cost',mincost)
    _,chosen_name,chosen,threshold=min(candidates,key=lambda z:z[0])
    dump(chosen,out/'churn_model.joblib'); reloaded=load(out/'churn_model.joblib')
    probs=reloaded.predict_proba(X_test)[:,1]; pred=(probs>=threshold).astype(int)
    assert np.array_equal(pred,(chosen.predict_proba(X_test)[:,1]>=threshold).astype(int))
    tn,fp,fn,tp=confusion_matrix(y_test,pred,labels=[0,1]).ravel(); metrics={'model':chosen_name,'threshold':float(threshold),'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp),'precision':float(precision_score(y_test,pred)),'recall':float(recall_score(y_test,pred)),'f1':float(f1_score(y_test,pred)),'cost':int(1200*fn+300*fp),'no_action_cost':int(1200*y_test.sum()),'test_churners':int(y_test.sum())}
    pd.DataFrame({'subscriber_id':ids_test.values,'churn_probability':probs,'churned':y_test.values}).to_csv(out/'test_scores.csv',index=False)
    print('TEST',json.dumps(metrics)); print('MODEL_RELOAD_MATCH',True)
    # Feature explanations from the fitted RF grid and LR grid.
    rf=rfgrid.best_estimator_; names=rf.named_steps['prep'].get_feature_names_out(); imp=rf.named_steps['model'].feature_importances_
    print('RF_IMPORTANCE',sorted(zip(names,imp),key=lambda x:-x[1])[:5])
    lm=lrgrid.best_estimator_; lnames=lm.named_steps['prep'].get_feature_names_out(); coef=lm.named_steps['model'].coef_[0]
    print('LR_COEFS',[(n,float(c)) for n,c in zip(lnames,coef) if any(k in n for k in ['support_calls_90d','tenure_months','n_failed_6m'])])
    (out/'part_b_metrics.json').write_text(json.dumps(metrics,indent=2))
if __name__=='__main__': run()
