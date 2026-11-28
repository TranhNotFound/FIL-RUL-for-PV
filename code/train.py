"""Refit one Recent outer fold using frozen prepared inputs and source-only OOF G0.

Outputs go to results/retrained, keeping the handed-over model artifacts intact.
"""
import argparse,json
import numpy as np
import pandas as pd
from paths import DATA,RESULTS
import pipeline,recent,readout,gamma


def train(held):
    folds=json.loads((DATA/'metadata/folds.json').read_text(encoding='utf8'))
    cfg=folds[held];sources=cfg['source_sites'];pack={};records={}
    for site in sources:
        a=pipeline.load_site(site);q=a['q'];n=len(q);r52=np.full(n,np.nan);tau=np.arange(1,53)/52
        for c in range(156,n-52):
            delta=(q[c+1:c+53]-q[c]).astype('float32');r52[c]=-(delta@tau)/(tau@tau)
        end=int(a['eol']) if np.isfinite(a['eol']) else n-1
        pack[site]=dict(q=q,r52=r52,local=-52*np.gradient(q),end=end)
        records[site]=recent.run(pipeline.observations(a),cfg['kalman'])[0]
    data=readout.collect(records,pack,sources,'future52')
    actor=readout.fit_heads(data,held,cfg['xgboost'])
    out=RESULTS/'retrained'/held;readout.save_heads(actor,out)
    oof=[];audit=[]
    event_sites=set(folds)
    for fold in range(3):
        val=sources[fold::3];training=[s for s in sources if s not in val]
        head=readout.fit_heads(data,held,cfg['xgboost'],allowed=training)
        assert held not in training and not set(val)&set(training)
        audit.append(dict(fold=fold,train=training,validation=val))
        for site in val:
            if site not in event_sites:continue
            rec=records[site];dh,dr=head.predict(rec['ctx'],rec['rpre'])
            raw=pd.DataFrame(dict(C=rec['C'],H=rec['Hpre']+dh,r=np.maximum(rec['rpre']+dr,1e-4)))
            a=pipeline.load_site(site);factor=float(a['factor'])
            for threshold in [.9,.875,.85]:
                low=np.isfinite(a['q']) & (a['q']*factor<=threshold)
                hits=np.flatnonzero(np.convolve(low.astype(int),np.ones(13,int),'valid')==13)
                if not len(hits):continue
                e=int(hits[0]);cs=rec['C'][rec['C']<e]
                if len(cs)>26:cs=cs[np.unique(np.round(np.linspace(0,len(cs)-1,26)).astype(int))]
                z=raw[raw.C.isin(cs)].copy();values=gamma.inputs(z.H,z.r,factor,threshold)
                values['site']=site;values['C']=z.C.to_numpy();values['threshold']=threshold;values['T']=e-z.C.to_numpy();oof.append(values)
    cal=pd.concat(oof,ignore_index=True);assert held not in set(cal.site)
    warm=cfg['gamma_warm_start'];fit=gamma.fit(cal,[warm['lb'],warm['ls']])
    (out/'gamma_G0.json').write_text(json.dumps(fit,indent=2),encoding='utf8')
    (out/'training_audit.json').write_text(json.dumps(dict(held=held,sources=sources,folds=audit,calibration_rows=len(cal),upstream_hyperparameters='inherited and frozen'),indent=2),encoding='utf8')
    cal.to_csv(out/'source_oof_calibration.csv',index=False)
    print(out)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--held',default='DKA_site_3');a=p.parse_args();train(a.held)
