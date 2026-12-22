from pathlib import Path
import sys,itertools,os
o=Path("outputs/spl_five_seed_comparison_20261217")
sys.path.insert(0,str(Path("outputs/spl_vh_lopo_rf_seeds_20261211").resolve()))
from run_rf_seed_stability import *
import sklearn
print(sklearn.__version__,g.make_model('V_global'),g.make_model('O'),g.make_model('D'),CLASSES,flush=True)

rb,pred,old,_=load_archive()
b=rb.b;prod=rb.prod
from run_readout_baselines import scaled_lr,feature_indices
assert scaled_lr().steps[-1][1].solver=='lbfgs'
o.mkdir(exist_ok=True)
def get(s,seed):
 tr=np.flatnonzero(np.isin(prod,s));te=np.flatnonzero(~np.isin(prod,s))
 assert not set(tr)&set(te)
 y=rb.labels(tr)
 ans={}
 for k in (['V','O'] if seed!=4201 else ['V','O','D','H','Q','A']):
  if k=='V':
   mu,sd=scale_params(rb.V,tr)
   x=design(rb.V,mu,sd)
   clf=g.make_model('V_global').set_params(random_state=seed).fit(x[tr],y)
  elif k in ['O','D']:
   x=b.arrays[k];clf=g.make_model(k)
   if k=='O':clf.set_params(random_state=seed+1)
   clf.fit(x[tr],y)
  else:
   if k=='A':rb.inputs[k]=rb.V[:,feature_indices()['SALAD_3C']]
   x=rb.inputs[k];clf,_=rb.hfit(tr,k)
  f=np.full((1568,3),np.nan);f[te]=g.aligned(clf,x[te]);ans[k]=f
 return ans
with threadpool_limits(limits=1):
 for seed in [4201,42,123,3407,2026]:
  for n in (4,3,2):
   for s in itertools.combinations(PRODUCTS,n):
    path=o/(str(seed)+'_'+''.join(str(list(PRODUCTS).index(i))for i in s)+'.npz')
    if not path.exists():np.savez(path,**get(s,seed))
   print('fit',seed,n,flush=True)

