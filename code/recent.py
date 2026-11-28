"""Fixed Recent26/4/.25; no challenger families or external project imports."""
import numpy as np
import pandas as pd
import kalman as K
START=156
STEP=4
DEFAULT=dict(half=26.,eta=4.,beta=.25,window=104,prior=[.8,.15,.05],kappa=.005,min_scores=3,support_n=6,channels='both')
MULT=np.array([1.,4.,16.])
class B:
    MULT=MULT
def quality_flags(obs):
    y = np.asarray(obs['y'])
    ok = np.isfinite(y)
    count = np.convolve(ok.astype(int), np.ones(13, int), mode='full')[:len(y)]
    consecutive = np.zeros(len(y), int)
    for t in range(len(y)):
        consecutive[t] = (consecutive[t-1] if t else 0) + 1 if ok[t] else 0
    return ok & (count >= 11) & (consecutive >= 4) & (obs['rs'] == 1) & (obs['repair13'] <= .1)
def clean_mask(obs):
    return np.isfinite(obs['y'])&(obs['rs']==1)&(obs['repair13']<=.1)

def huber_native(e,k=.005):
    a=np.abs(e);return np.where(a<=k,.5*e*e,k*(a-.5*k))/k
def replay_bank(obs,cfg,stop=None,*,multipliers=B.MULT):
    n=len(obs['y']) if stop is None else min(stop+1,len(obs['y']));th=K.theta_from_cfg(cfg);fm,q,p=K.mats(th)
    multipliers=np.asarray(multipliers,dtype=float);branches=len(multipliers)
    qs=np.repeat(q[None],branches,axis=0);qs[:,:2,:2]+=(multipliers-1)[:,None,None]*th['a']*K.CV
    x=np.zeros((branches,6));P=np.repeat(p[None],branches,axis=0);xs=np.zeros((n,branches,6));xs[:,:,0]=1.;Ps=np.zeros((n,branches,6,6));started=False
    for t in range(n):
        valid=np.isfinite(obs['y'][t])
        if not started:
            if not valid:Ps[t]=P;continue
            x[:,0]=obs['y'][t];started=True
        else:x=x@fm.T;P=fm@P@fm.T+qs
        if valid:
            pz=P@K.Z;hph=pz@K.Z;inn=obs['y'][t]-x@K.Z;rn=th['r']*obs['rs'][t];sn=hph+rn;re=rn*(4+inn**2/sn)/5
            gain=pz/(hph+re)[:,None];x+=gain*inn[:,None];A=np.eye(6)[None]-gain[:,:,None]*K.Z[None,None,:]
            P=A@P@A.transpose(0,2,1)+re[:,None,None]*gain[:,:,None]*gain[:,None,:]
        P=.5*(P+P.transpose(0,2,1));xs[t]=x;Ps[t]=P
    return dict(x=xs,P=Ps,quality=quality_flags(obs)[:n])
def stats(z):
    """Window statistics in the exact 11-column order of FE.win_stats."""
    w=z.shape[1];tt=np.arange(w)/52;tt-=tt.mean();q=np.quantile(z,[.1,.25,.5,.75,.9],axis=1);med=np.median(z,axis=1);half=w//2
    return np.column_stack([z.mean(1),z.std(1),*q,1.4826*np.median(abs(z-med[:,None]),axis=1),((z-z.mean(1)[:,None])@tt)/(tt@tt),z[:,-1]-z.mean(1),z[:,-half:].mean(1)-z[:,:half].mean(1)])

class F:
    stats=staticmethod(stats)
def raw_fast_errors(obs,bank,cfg):
    n,branches=bank['x'].shape[:2];errors=np.full((n,2,branches),np.nan);origins=np.full((n,2),-1,int);counts=np.zeros((n,2),int)
    clean=clean_mask(obs);fm=K.mats(K.theta_from_cfg(cfg))[0];powers={h:np.linalg.matrix_power(fm,h) for h in range(1,27)}
    for a in range(START,n,STEP):
        if not bank['quality'][a]:continue
        h=bank['x'][a,:,0];r=-bank['x'][a,:,1]*52/K.Y_
        for j,lead in enumerate([13,26]):
            m=a+lead
            if m>=n or np.any(obs['rs'][a:m+1]!=1):continue
            u=np.arange(m-12,m+1);ok=clean[u]
            if ok.sum()<11:continue
            u=u[ok];leads=u-a
            season=np.array([(powers[int(k)]@bank['x'][a,0])[2]+(powers[int(k)]@bank['x'][a,0])[4] for k in leads])
            errors[m,j]=h-r*leads.mean()/52+season.mean()-obs['y'][u].mean();origins[m,j]=a;counts[m,j]=len(u)
    return dict(errors=errors,origins=origins,counts=counts)

def evidence_stats(ev,spec,scale=.003):
    loss=huber_native(ev['errors'],spec['kappa'])/scale;n=len(loss)
    delta=np.zeros_like(loss);rel=np.zeros((n,2));num=np.zeros((n,2),int);age=np.full((n,2),np.nan)
    for t in range(START,n):
        lo=max(START,t-spec['window'])
        for k in range(2):
            tt=np.arange(lo,t);tt=tt[np.isfinite(loss[lo:t,k]).all(1)];num[t,k]=len(tt)
            if len(tt):age[t,k]=t-1-tt[-1]
            if len(tt)<spec['min_scores']:continue
            w=2.**(-(t-1-tt)/spec['half']);z=loss[tt,k];delta[t,k]=np.average(z-z[:,0:1],axis=0,weights=w)
            rel[t,k]=min(1.,len(tt)/spec['support_n'])*2.**(-age[t,k]/spec['half'])
    return dict(delta=delta,reliability=rel,count=num,age=age)

def selector(bank,stat,spec):
    channels=[0,1] if spec['channels']=='both' else ([0] if spec['channels']=='13' else [1])
    rel=stat['reliability'][:,channels];dl=stat['delta'][:,channels];support=np.minimum(1.,rel.mean(1));risk=(rel[:,:,None]*dl).mean(1)
    logits=np.log(spec['prior'])-spec['eta']*risk;logits-=logits.max(1)[:,None]
    targets=np.exp(logits);targets/=targets.sum(1)[:,None];targets*=support[:,None];targets[:,0]+=1-support
    n,branches=bank['x'].shape[:2];weights=np.zeros((n,branches));updated=np.zeros(n,bool);w=np.eye(1,branches)[0]
    for t in range(n):
        if t>=START and bank['quality'][t]:w=(1-spec['beta'])*w+spec['beta']*targets[t];updated[t]=True
        weights[t]=w
    h=np.einsum('nm,nm->n',weights,bank['x'][:,:,0]);r=np.einsum('nm,nm->n',weights,-bank['x'][:,:,1]*52/K.Y_)
    return dict(H=h,r=r,weights=weights,updated=updated,support=support,target_weights=targets)

def records(path,obs):
    cs=np.arange(START,len(path['H']),STEP);h=path['H'];r=path['r'];ctx=obs['static'][cs].copy()
    for j,w in enumerate([13,26,52,104]):ctx[:,j*11:(j+1)*11]=F.stats(np.lib.stride_tricks.sliding_window_view(h,w)[cs-w+1])
    ctx[:,88]=h[cs];ctx[:,89]=h[cs];ctx[:,90]=r[cs];ctx[:,91]=0.;ctx[:,92]=h[cs];ctx[:,93]=h[cs]-h[cs-13];ctx[:,94:96]=0.;ctx[:,98]=0.
    return dict(C=cs,ctx=np.nan_to_num(ctx),Hpre=h[cs],rpre=r[cs],H=h[cs],r=r[cs],active=path['updated'][cs])

def run(observations, config):
    bank=replay_bank(observations,config)
    errors=raw_fast_errors(observations,bank,config)
    path=selector(bank,evidence_stats(errors,DEFAULT),DEFAULT)
    return records(path,observations),path,bank


def static_context(y, mask, dates):
    """Rebuild all non-state context from observable history and calendar only.

    State-derived slots are overwritten by records(); no PF trajectory is needed.
    """
    n=len(y);cs=np.arange(START,n);context=np.zeros((n,107))
    values=pd.Series(y).ffill().fillna(1.).to_numpy()
    for j,w in enumerate([13,26,52,104]):
        context[cs,44+j*11:44+(j+1)*11]=F.stats(np.lib.stride_tricks.sliding_window_view(values,w)[cs-w+1])
        context[cs,103+j]=np.lib.stride_tricks.sliding_window_view(mask,w)[cs-w+1].mean(1)
    angle=2*np.pi*(pd.DatetimeIndex(dates)[cs].dayofyear.to_numpy()-1)/365.25
    context[cs,97]=cs/52
    context[cs,99:103]=np.c_[np.sin(angle),np.cos(angle),np.sin(2*angle),np.cos(2*angle)]
    return context
