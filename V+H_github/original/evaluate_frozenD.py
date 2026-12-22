from pathlib import Path
import sys,itertools,os
o=Path("outputs/spl_five_seed_comparison_20261217")
sys.path.insert(0,str(Path("outputs/spl_vh_lopo_rf_seeds_20261211").resolve()))
from run_rf_seed_stability import *
import sklearn
print(sklearn.__version__,g.make_model('V_global'),g.make_model('O'),g.make_model('D'),CLASSES,flush=True)

from sklearn.metrics import f1_score
rb=Readouts(load_bundle())
b=rb.b;prod=rb.prod
tab=PAPER/'hacse_vh_matched_baselines/tables'
traces=pd.read_csv(V10/'tables/scored_predictions.csv',dtype={'split':str})
traces=traces[(traces.experiment=='lopo')&(traces.condition=='original')]
lt=pd.read_csv(tab/'leave_two_by_product.csv')
folds=pd.read_csv(PAPER/'hacse_vh_complete_evaluation/leave_two/predictions_label_free.csv')
previous=pd.read_csv(OUT/'RF_SEED_PREDICTIONS_LABEL_FREE.csv')
frozen={'CLIP_linear_clean','Qwen_linear_clean','CSAD_3C','SALAD_CSAD_simple','SALAD_3C'}
def calc(q):
 y=b.clean.iloc[q.row_index.to_numpy()]
 assert np.array_equal(y.sample_key,q.sample_key) and np.array_equal(y.original_image_sha256,q.original_image_sha256)
 assert np.array_equal(y['product'],q['product']) and not q.row_index.duplicated().any()
 assert np.allclose(q[P_COLS].sum(1),1) and np.array_equal(np.array(CLASSES)[q[P_COLS].values.argmax(1)],q.prediction)
 yy=y.true_label.to_numpy();pp=q.prediction.to_numpy()
 f=f1_score(yy,pp,labels=CLASSES,average=None)
 return np.r_[np.mean(yy==pp),f.mean(),f]
fields=['accuracy','macro_f1','f1_normal','f1_logical','f1_structural']
def check(preds,seed):
 rows=[];audit=[]
 for (method,split),q in preds.groupby(['method','split']):
  ex='lopo' if '+' not in split else 'l2po'
  assert set(q.row_index)==set(np.flatnonzero(np.isin(prod,split.split('+'))))
  for product,u in q.groupby('product'):
   v=calc(u);rows.append([seed,ex,method,split,product,len(u),*v])
   if seed==4201:
    if ex=='lopo':
     z=traces[(traces.method==method)&(traces.split==split)]
    elif method in ('V','VH'):
     z=folds[(folds.method==method)&(folds.split==split)&(folds['product']==product)]
    else:
     z=lt[(lt.method==method)&(lt.split==split)&(lt['product']==product)]
    if 'prediction' in z.columns:
     match=z.sort_values('row_index');a=u.sort_values('row_index')
     assert np.array_equal(match.sample_key,a.sample_key)
     diff=(match.prediction.values!=a.prediction.values).sum()
     err=abs(match[P_COLS].values-a[P_COLS].values).max()
    else:
     diff=int(not np.allclose(z[fields].values,v,atol=1e-10,rtol=0));err=abs(z[fields].values-v).max()
    audit.append([ex,method,split,product,diff,err])
   if ex=='lopo' and method=='VH':
    z=previous[(previous.seed==seed)&(previous.split==split)].sort_values('row_index')
    assert np.array_equal(z.prediction,u.sort_values('row_index').prediction),('VH mismatch',seed,split)
 a=pd.DataFrame(audit,columns=['protocol','method','split','product','mismatch','max_err'])
 if len(a):print(a.groupby(['protocol','method'])[['mismatch','max_err']].max())
 return pd.DataFrame(rows,columns=['seed','protocol','method','split','product','n']+fields),a
ar=ArchivedBlocks(b)
def frozen_d(s):
 z=np.full((1568,3),np.nan)
 if len(s)==4:
  q=traces[(traces.method=='D')&(~traces['product'].isin(s))]
  z[q.row_index]=q[P_COLS].values
 elif len(s)==3:
  for k in set(PRODUCTS)-set(s):
   z[prod==k]=ar.older_held(s,k)[:,6:9]
 else:
  q=ar.v5oof[ar.v5oof.branch_fit_products.eq(';'.join(stable_names(s)))]
  assert np.array_equal(q.original_image_sha256,b.clean.iloc[q.row_index].original_image_sha256)
  z[q.row_index]=q[['pD_'+c for c in CLASSES]].values
 assert np.isfinite(z[~np.isin(prod,s)]).all()
 return z
def branches(seed):
 cache={}
 for n in (2,3,4):
  for s in itertools.combinations(PRODUCTS,n):
   code=''.join(str(list(PRODUCTS).index(i))for i in s)
   vals={}
   for j in set([4201,seed]) if seed==4201 else [4201,seed]:
    with np.load(o/f'{j}_{code}.npz')as data: vals.update(dict(data))
   vals["D"]=frozen_d(s);cache[s]=vals
 out=[]
 for s,probs in cache.items():
  if len(s)<3:continue
  tr=np.flatnonzero(np.isin(prod,s));te=np.flatnonzero(~np.isin(prod,s))
  split='+'.join(sorted(set(prod[te])))
  def stack(keys):
   z=np.full((len(tr),len(keys)*3),np.nan)
   for held in s:
    use=prod[tr]==held;inner=cache[tuple(x for x in s if x!=held)]
    z[use]=np.hstack([inner[k][tr[use]]for k in keys])
   assert np.isfinite(z).all()
   return g.aligned(historic_meta(z,rb.labels(tr)),np.hstack([probs[k][te]for k in keys]))
  methods={'V':probs['V'][te],'VH':stack('VH'),'VD':stack('VD'),'G_frozen' if len(s)==4 else 'G':stack('VOD')}
  if seed==4201:methods.update({'CSAD_3C':probs['H'][te],'SALAD_CSAD_simple':probs['Q'][te],'SALAD_3C':probs['A'][te]})
  for m,pr in methods.items():
   out.append(make_prediction(b.clean.iloc[te],pr,m).assign(seed=seed,split=split))
 return pd.concat(out,ignore_index=True)
with threadpool_limits(limits=1):
 for seed in [4201,42,123,3407,2026]:
  for part in ['dino','rgb','branch']:
   if part!='branch':
    fl=list(o.glob(f'{part}_{seed}_*.csv'))
    if len(fl)!=15:continue
    preds=pd.concat([pd.read_csv(f) for f in fl],ignore_index=True)
   else:
    if len(list(o.glob(f'{seed}_*.npz')))!=25:continue
    preds=branches(seed)
    preds.to_csv(o/f'preds_{seed}.csv',index=False)
   stats,checks=check(preds,seed)
   stats.to_csv(o/f'byprod_{seed}_{part}.csv',index=False)
   if len(checks):checks.to_csv(o/f'check_{part}.csv',index=False)
   print(seed,part,flush=True)

