"""Verify the refactor against saved Recent state, point and G0 predictions."""
import ast,json
from pathlib import Path
import numpy as np
import pandas as pd
from paths import DATA,RESULTS,ROOT
import pipeline,gamma,preprocessing,recent


def main():
    checks=[]
    for p in Path(__file__).resolve().parent.glob('*.py'):ast.parse(p.read_text(encoding='utf8'))
    health=pd.read_csv(RESULTS/'health_rate.csv');scores=pd.read_csv(RESULTS/'rul_predictions.csv')
    for held in health.site.unique():
        pred,path=pipeline.predict(held,held);gold=health[health.site==held]
        z=gold.merge(pred,on=['site','C'],suffixes=('_gold','_new'),validate='one_to_one')
        assert len(z)==len(gold)
        delta=max(float(np.max(abs(z[f'{k}_new']-z[f'{k}_gold']))) for k in ['H','r','H_native','r_native'])
        assert delta<1e-7,(held,'state/head drift',delta)
        assert np.allclose(path['weights'].sum(1),1)
        a=pipeline.load_site(held);factor=float(a['factor'])
        params=json.loads((RESULTS/'models'/held/'gamma_G0.json').read_text())['parameters']
        point=scores[(scores.site==held)&(scores.model=='point')].merge(pred,on=['site','C'],validate='many_to_one')
        error=np.max(abs(gamma.point(point.H,point.r,factor,point.threshold)-point.pred));assert error<1e-6
        g=scores[(scores.site==held)&(scores.model=='G0')].merge(pred,on=['site','C'],validate='many_to_one')
        grid=np.arange(1561,dtype=float);F=gamma.cdf(gamma.inputs(g.H,g.r,factor,g.threshold),[params['lb'],params['ls']],grid)
        assert np.isfinite(F).all() and (np.diff(F,axis=1)>=-1e-12).all()
        q=gamma.quantiles(F,grid);qerror=np.max(abs(q-g[[f'q{t:g}' for t in gamma.TAUS]].to_numpy()))
        assert qerror<1e-6,(held,'G0 quantile',qerror)
        crps=np.trapezoid((F-(grid[None,:]>=g['T'].to_numpy()[:,None]))**2,grid,axis=1)
        crpserror=np.max(abs(crps-g.CRPS));assert crpserror<1e-6
        checks.append(dict(held=held,state_head_max_error=delta,point_max_error=float(error),G0_quantile_max_error=float(qerror),G0_CRPS_max_error=float(crpserror)))
        if held=='DKA_site_3':
            cut=400;obs=pipeline.observations(a)
            cfg=json.loads((DATA/'metadata/folds.json').read_text())[held]['kalman']
            short,short_path,_=recent.run({k:v[:cut] for k,v in obs.items()},cfg)
            assert np.allclose(short_path['weights'],path['weights'][:cut],atol=1e-12,rtol=0)
            assert np.allclose(short['Hpre'],pred.H_native.iloc[:len(short['C'])],atol=1e-12,rtol=0)
        print('PASS',held,flush=True)
    # Verify that the curated daily inputs reproduce the archived weekly stream.
    rebuilt=preprocessing.rebuild('DKA_site_3').recent_observation.to_numpy();original=pipeline.load_site('DKA_site_3')['v3']
    assert np.array_equal(np.isnan(rebuilt),np.isnan(original))
    preprocessing_error=float(np.nanmax(abs(rebuilt-original)));assert preprocessing_error<1e-10
    assert len(scores)==468 and set(scores.model)=={'point','G0'}
    result=dict(passed=True,checks=checks,preprocessing_site='DKA_site_3',preprocessing_max_error=preprocessing_error,prefix_invariance_checked=True,models=list(scores.model.unique()),rul_rows=len(scores),health_rate_rows=len(health),scope='Forward replay + exported heads + G0 distributions + daily-to-weekly preprocessing; no full raw retraining')
    (RESULTS/'validation.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
