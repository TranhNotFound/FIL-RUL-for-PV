"""Rebuild the Recent weekly observation stream with frozen masks/normalizers."""
import argparse
import numpy as np
import pandas as pd
from paths import DATA,RESULTS
from power_filter import filter_daily_power,weekly_power_indices,PowerFilterConfig

def rebuild(site,from_raw=False):
    if from_raw:
        from raw_weather import daily_from_raw
        daily=daily_from_raw(site)
    else:
        daily=pd.read_csv(DATA/'daily'/f'{site}.csv',index_col=0,parse_dates=True)
    a=np.load(DATA/'processed'/f'{site}.npz')
    filtered=filter_daily_power(daily,PowerFilterConfig.bootstrap_safe())
    denominator=pd.Series(a['denominator'],index=pd.DatetimeIndex(a['dates']))
    weekly=weekly_power_indices(filtered,denominator).reindex(denominator.index)
    rawmask=a['valid_raw_mask'].astype(bool)
    weekly.loc[~rawmask,['wcpr_raw','wcpr_filtered']]=np.nan
    y=weekly.wcpr_filtered.to_numpy()/float(a['norm']);y[:52]=np.nan
    y[~np.isfinite(a['raw'])]=np.nan
    weekly['recent_observation']=y
    return weekly

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--site',default='DKA_site_3');p.add_argument('--from-raw',action='store_true');a=p.parse_args()
    out=RESULTS/'recomputed';out.mkdir(exist_ok=True)
    rebuild(a.site,a.from_raw).to_csv(out/f'{a.site}_weekly.csv',index_label='date')
