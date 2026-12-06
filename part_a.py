"""Part A: audit, clean, persist and query the synthetic exports."""
from pathlib import Path
import sqlite3
import pandas as pd

ROOT=Path(__file__).resolve().parent

def run():
    """Create clean CSVs, SQLite tables and the four required SQL query outputs."""
    raw=ROOT/'data/raw'; clean=ROOT/'data/clean'; clean.mkdir(parents=True,exist_ok=True)
    s=pd.read_csv(raw/'subscribers.csv',dtype={'subscriber_id':str})
    r=pd.read_csv(raw/'recharges.csv',dtype={'subscriber_id':str})
    p=pd.read_csv(raw/'plans.csv')
    print('RAW AUDIT subscribers',s.shape,'duplicates',int(s.duplicated().sum()),'distinct IDs',s.subscriber_id.nunique())
    print('RAW AUDIT recharges',r.shape,'duplicates',int(r.duplicated().sum()),'distinct IDs',r.recharge_id.nunique())
    for name,df in [('subscribers',s),('recharges',r)]:
        print('\n',name,'dtypes\n',df.dtypes.to_string())
        print('missing count / percent\n',pd.DataFrame({'missing':df.isna().sum(),'pct':(df.isna().mean()*100).round(2)}).to_string())
    s=s.drop_duplicates().copy()
    city_map={'bangalore':'Bengaluru','bengaluru':'Bengaluru','bombay':'Mumbai','mumbai':'Mumbai','madras':'Chennai','chennai':'Chennai','calcutta':'Kolkata','kolkata':'Kolkata','new delhi':'Delhi','delhi':'Delhi','hyd':'Hyderabad','hyderabad':'Hyderabad','pune':'Pune'}
    s['city']=s.city.astype(str).str.strip().str.lower().map(city_map)
    s['auto_renew']=s.auto_renew.astype(str).str.strip().str.lower().map({'yes':'Yes','y':'Yes','no':'No','n':'No'})
    s['age']=pd.to_numeric(s.age,errors='coerce'); s.loc[~s.age.between(10,100),'age']=pd.NA
    for c in ['tenure_months','add_on_count','monthly_recharge_inr','hours_watched_per_week','hd_hours_per_week','sports_hours_per_week','channels_watched','support_calls_90d','churned']:
        s[c]=pd.to_numeric(s[c],errors='coerce')
    s['next_cycle_recharge_inr']=pd.to_numeric(s.next_cycle_recharge_inr,errors='coerce')
    print('CLEAN subscribers',s.shape,'city',s.city.value_counts().to_dict(),'auto',s.auto_renew.value_counts().to_dict(),'missing age',int(s.age.isna().sum()),'missing payment',int(s.payment_mode.isna().sum()),'churn',int(s.churned.sum()),round(s.churned.mean()*100,2))
    r=r.drop_duplicates().copy(); r=r[r.subscriber_id.isin(s.subscriber_id)].copy()
    r['status']=r.status.astype(str).str.strip().str.lower()
    r['amount_inr']=pd.to_numeric(r.amount_inr.astype(str).str.replace('INR ','',regex=False),errors='coerce')
    fallback=s.set_index('subscriber_id').monthly_recharge_inr
    bad=r.amount_inr.isna(); r.loc[bad,'amount_inr']=r.loc[bad,'subscriber_id'].map(fallback)
    r['recharge_date']=pd.to_datetime(r.recharge_date).dt.strftime('%Y-%m-%d')
    print('CLEAN recharges',r.shape,'rebuilt amounts',int(bad.sum()),'status',r.status.value_counts().to_dict(),'successful total',int(r.loc[r.status=='success','amount_inr'].sum()))
    s.to_csv(clean/'subscribers.csv',index=False); r.to_csv(clean/'recharges.csv',index=False); p.to_csv(clean/'plans.csv',index=False)
    db=ROOT/'data/tataplay.db'; db.parent.mkdir(exist_ok=True)
    if db.exists(): db.unlink()
    with sqlite3.connect(db) as con:
        s.to_sql('subscribers',con,index=False); r.to_sql('recharges',con,index=False); p.to_sql('plans',con,index=False)
        q=(ROOT/'sql/queries.sql').read_text()
        statements=[x.strip() for x in q.split(';') if x.strip()]
        for i,stmt in enumerate(statements,1):
            df=pd.read_sql_query(stmt,con)
            print(f'\nSQL Q{i} rows={len(df)}\n',df.head(10).to_string(index=False))
        print('\nQ1 pandas cross-check\n',r[r.status=='success'].merge(s[['subscriber_id','plan_id']],on='subscriber_id').merge(p,on='plan_id').groupby('plan_name').amount_inr.sum().sort_values(ascending=False).head(1))
if __name__=='__main__': run()
