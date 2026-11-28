"""Two Recent residual heads; portable XGBoost JSON, no pickle required."""
import json
import numpy as np
from xgboost import XGBRegressor
NOAGE=[i for i in range(107) if i not in [97,99,100,101,102]+list(range(44,88))]
SEEDS=[5000,5001]
def collect(records,pack,sites,rate_kind):
    arr=[]
    for s in sites:
        z=records[s];c=z['C'];hm=(c<=pack[s]['end'])&np.isfinite(pack[s]['q'][c])&np.isfinite(z['Hpre']);rm=(c+52<=pack[s]['end'])&np.isfinite(z['rpre']);target=pack[s]['r52' if rate_kind=='future52' else 'local'][c]
        arr.append(dict(site=np.repeat(s,len(c)),C=c,ctx=z['ctx'],H=z['Hpre'],r=z['rpre'],true=pack[s]['q'][c],rate=target,hm=hm,rm=rm&np.isfinite(target)))
    return {k:np.concatenate([a[k] for a in arr]) for k in arr[0]}

def site_weights(ss):
    u,c=np.unique(ss,return_counts=True);counts=dict(zip(u,c));return np.array([1/(len(u)*counts[s]) for s in ss])

class Actor:
    def __init__(self,hmodels,rmodels,shrink,rate_kind):self.hm=hmodels;self.rm=rmodels;self.shrink=shrink;self.rate_kind=rate_kind
    def predict(self,ctx,r):
        ctx=np.asarray(ctx,dtype='float32');xx=np.column_stack([ctx[:,NOAGE],r]).astype('float32')
        dh=self.shrink*.003*np.mean([m.get_booster().inplace_predict(ctx) for m in self.hm],axis=0)
        dr=.01*np.mean([m.get_booster().inplace_predict(xx) for m in self.rm],axis=0)
        return dh.astype(float),dr.astype(float)

def fit_heads(data, held, config, allowed=None):
    selected=np.ones(len(data['C']),bool) if allowed is None else np.isin(data['site'],allowed)
    assert not np.any(selected & (data['site']==held))
    xp=config['parameters']; output=[]
    for which,scale in [('h',.003),('r',.01)]:
        mask=selected & data['hm' if which=='h' else 'rm']
        X=data['ctx'][mask] if which=='h' else np.c_[data['ctx'][mask][:,NOAGE],data['r'][mask]]
        target=(data['true'][mask]-data['H'][mask]) if which=='h' else (data['rate'][mask]-data['r'][mask])
        weights=site_weights(data['site'][mask]); models=[]
        for seed in SEEDS:
            model=XGBRegressor(n_estimators=xp['trees'],max_depth=xp['depth'],learning_rate=xp['lr'],min_child_weight=xp['child'],reg_lambda=xp['l2'],subsample=.8,colsample_bytree=.8,tree_method='hist',max_bin=64,objective='reg:squarederror',eval_metric='mae' if which=='h' else None,random_state=seed,n_jobs=1,verbosity=0)
            model.fit(X,target/scale,sample_weight=weights*len(weights));models.append(model)
        output.append(models)
    return Actor(output[0],output[1],config['shrink'],'future52')

def save_heads(actor, directory):
    directory.mkdir(parents=True,exist_ok=True)
    for name,models in [('health',actor.hm),('rate',actor.rm)]:
        for index,model in enumerate(models):model.save_model(directory/f'{name}_{index}.json')
    (directory/'head_config.json').write_text(json.dumps(dict(shrink=actor.shrink,seeds=SEEDS)),encoding='utf8')

def load_heads(directory):
    cfg=json.loads((directory/'head_config.json').read_text(encoding='utf8'));heads=[]
    for name in ['health','rate']:
        models=[]
        for i in range(2):
            model=XGBRegressor();model.load_model(directory/f'{name}_{i}.json');models.append(model)
        heads.append(models)
    return Actor(*heads,cfg['shrink'],'future52')
