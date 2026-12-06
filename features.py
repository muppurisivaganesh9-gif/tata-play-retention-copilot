"""Shared point-in-time subscriber feature construction for training and scoring."""
import pandas as pd

SNAPSHOT = pd.Timestamp('2026-03-31')
NUMERIC_FEATURES = ['tenure_months','age','add_on_count','monthly_recharge_inr','hours_watched_per_week','hd_hours_per_week','sports_hours_per_week','channels_watched','support_calls_90d','n_success_6m','n_failed_6m','recency_days']
CATEGORICAL_FEATURES = ['city','plan_id','payment_mode','auto_renew']
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

def add_recharge_features(subscribers, recharges):
    """Attach six-month successful/failed counts and last-success recency as of cutoff."""
    r = recharges.copy()
    r['recharge_date'] = pd.to_datetime(r['recharge_date'])
    r = r[r['recharge_date'] <= SNAPSHOT]
    g = r.assign(success=(r.status == 'success').astype(int), failed=(r.status == 'failed').astype(int)).groupby('subscriber_id')
    counts = g[['success','failed']].sum().rename(columns={'success':'n_success_6m','failed':'n_failed_6m'})
    last = r[r.status == 'success'].groupby('subscriber_id').recharge_date.max()
    out = subscribers.merge(counts, on='subscriber_id', how='left')
    out['n_success_6m'] = out.n_success_6m.fillna(0).astype(int)
    out['n_failed_6m'] = out.n_failed_6m.fillna(0).astype(int)
    out['last_success'] = out.subscriber_id.map(last)
    out['recency_days'] = (SNAPSHOT - out.last_success).dt.days
    return out.drop(columns=['last_success'])
