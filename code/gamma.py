"""Recent + G0 Gamma first-passage model. Parameters: log beta, log sigma only."""
import functools
import numpy as np
import pandas as pd
from scipy.special import gammaincc,ndtr
from scipy.optimize import minimize
GRID=np.r_[0.,np.unique(np.round(np.geomspace(1,1560,170)))]
TAUS=np.array([.05,.1,.25,.5,.75,.9,.95])
BOUNDS=[(-5,5.3),(-5,4.6)]
@functools.lru_cache(None)
def legendre(n):return np.polynomial.legendre.leggauss(n)

def inputs(H,r,factor,threshold):
    h,r,f,th=np.broadcast_arrays(H,r,factor,threshold)
    return pd.DataFrame(dict(d=np.maximum(1000*(h.ravel()*f.ravel()-th.ravel()),.001),nu=np.maximum(r.ravel(),1e-4)*f.ravel()*1000/52))

def point(H,r,factor,threshold):
    z=inputs(H,r,factor,threshold)
    return np.clip(z.d.to_numpy()/z.nu.to_numpy(),1,1560)

def cdf(z,p,grid=GRID,nodes=64):
    beta=np.exp(p[0]);sd=np.exp(p[1]);d=z.d.to_numpy()[:,None];eps=.001
    mean=z.nu.to_numpy()[:,None]*grid[None,1:];shape=mean/beta;var=mean*beta
    xx,ww=legendre(nodes);q0=ndtr((eps-d)/sd)
    low=np.maximum(eps,mean-np.sqrt(56*var));high=mean+np.sqrt(56*var)+28*beta
    a=np.maximum(low,d-8*sd);b=np.maximum(a,np.minimum(high,d+8*sd));half=(b-a)/2;mid=(a+b)/2
    value=q0*gammaincc(shape,eps/beta)+np.maximum(ndtr((low-d)/sd)-q0,0)
    integral=np.zeros_like(mean)
    for node,weight in zip(xx,ww):
        gap=mid+half*node;norm=(gap-d)/sd
        integral+=weight*gammaincc(shape,gap/beta)*np.exp(-.5*norm*norm)/(np.sqrt(2*np.pi)*sd)
    result=np.zeros((len(z),len(grid)));result[:,1:]=value+half*integral
    return np.maximum.accumulate(np.clip(result,0,1),axis=1)

def quantiles(F,grid):
    return np.array([np.interp(TAUS,np.maximum.accumulate(f)+1e-12*np.arange(len(f)),grid,right=grid[-1]) for f in F])

def fit(z,start):
    w=1/z.groupby(['site','threshold']).C.transform('size').to_numpy();w/=w.sum()
    simplex=np.repeat(np.asarray(start)[None],3,axis=0)
    for j in range(2):simplex[j+1,j]+=.15 if start[j]+.15<=BOUNDS[j][1] else -.15
    def objective(p):
        F=cdf(z,p,nodes=16);truth=GRID[None,:]>=z['T'].to_numpy()[:,None]
        return float(w@np.trapezoid((F-truth)**2,GRID,axis=1))
    opt=minimize(objective,start,method='Nelder-Mead',bounds=BOUNDS,options=dict(maxiter=180,xatol=.015,fatol=.002,initial_simplex=simplex))
    return dict(parameters=dict(lb=float(opt.x[0]),ls=float(opt.x[1])),source_CRPS=float(opt.fun),success=bool(opt.success),iterations=int(opt.nit))
