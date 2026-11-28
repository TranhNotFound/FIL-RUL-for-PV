"""Replay a saved outer-fold Recent model, without labels in inference."""
import argparse,json
import numpy as np
import pandas as pd
from paths import DATA,RESULTS
import recent,readout,gamma

def load_site(site):
    return dict(np.load(DATA/'processed'/f'{site}.npz',allow_pickle=False))

def observations(a):
    return dict(y=a['v3'],rs=a['rs'],repair13=a['repair13'],static=recent.static_context(a['v3'],a['mask'],a['dates']))

def predict(site,held):
    a=load_site(site);cfg=json.loads((DATA/'metadata/folds.json').read_text(encoding='utf8'))[held]
    record,path,bank=recent.run(observations(a),cfg['kalman'])
    heads=readout.load_heads(RESULTS/'models'/held);dh,dr=heads.predict(record['ctx'],record['rpre'])
    return pd.DataFrame(dict(site=site,held=held,C=record['C'],H_native=record['Hpre'],r_native=record['rpre'],H=record['Hpre']+dh,r=np.maximum(record['rpre']+dr,1e-4))),path

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--site',default='DKA_site_3');p.add_argument('--held',default='DKA_site_3');p.add_argument('--threshold',type=float,default=.85);a=p.parse_args()
    out=RESULTS/'recomputed';out.mkdir(exist_ok=True);frame,path=predict(a.site,a.held)
    factor=float(load_site(a.site)['factor']);frame['threshold']=a.threshold;frame['RUL_point']=gamma.point(frame.H,frame.r,factor,a.threshold)
    params=json.loads((RESULTS/'models'/a.held/'gamma_G0.json').read_text(encoding='utf8'))['parameters'];grid=np.arange(1561,dtype=float)
    F=gamma.cdf(gamma.inputs(frame.H,frame.r,factor,a.threshold),[params['lb'],params['ls']],grid);q=gamma.quantiles(F,grid)
    for i,t in enumerate(gamma.TAUS):frame[f'G0_q{t:g}']=q[:,i]
    frame.to_csv(out/f'{a.site}_{a.held}_predictions.csv',index=False)
