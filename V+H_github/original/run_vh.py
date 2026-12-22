"""Run frozen V+H main classification, held-product and labelled-budget experiments."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from functools import lru_cache
from pathlib import Path
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent
V6=PROJECT/"hacse_o_branch_replacement_v6"
sys.path.insert(0,str(V6))
from run_o_replacement import ArchivedBlocks, V4, historic_meta, save_joblib, load_listed
from v5_common import CLASSES, IDS, METADATA, P_COLS, PRODUCTS, SOURCE, SUITE, commit, contexts, dump, \
    file_sha, g, index_hash, load_bundle, load_json, stable_names, train_rows, write_csv
from v5_models import check_probs
from suite_common import frozen_heads, make_prediction
from recover_frozen_heads import design, scale_params
from run_readout_baselines import scaled_lr

CONFIG=ROOT/"PROTOCOL.json"
P5=PROJECT/"clean_hacse_reconstruction/clean_fivefold_run_p5_2_v1"
V7=PROJECT/"hacse_d_ablation_probability_v7"


def freeze(folder,frame,extra):
    if "true_label" in frame or frame.duplicated(["experiment","case","seed","split","method","row_index","condition"]).any():
        raise ValueError("Invalid freeze identity or includes held labels")
    f=folder/"predictions_label_free.csv"
    write_csv(f,frame)
    commit(folder/"freeze.json",dump({"rows":len(frame),"predictions_sha256":file_sha(f),"protocol_sha256":file_sha(CONFIG),
        "frozen_local":datetime.now().astimezone().isoformat(),**extra}))


def verified_forecasts(folder):
    f=folder/"predictions_label_free.csv"
    rec=load_json(folder/"freeze.json")
    if rec["predictions_sha256"]!=file_sha(f) or rec["protocol_sha256"]!=file_sha(CONFIG):
        raise ValueError(f"Forecast freeze differs: {folder}")
    x=pd.read_csv(f,dtype={"case":str})
    if len(x)!=rec["rows"]:
        raise ValueError("Unexpected forecast count")
    return x


class Readouts:
    def __init__(self,bundle,jobs=4):
        self.b=bundle
        self.V=bundle.arrays["V"]
        self.prod=bundle.clean["product"].to_numpy()
        self.h=bundle.idx["H"]
        self.inputs={"H":self.V[:,[self.h]],"Q":self.V[:,[bundle.idx[k] for k in ("A","Gs","C","H")]]}
        self.jobs=jobs

    def labels(self,t):
        return self.b.labels(t,tuple(set(self.prod[t])))

    def hfit(self,ids,key="H"):
        trials={}
        for C in (.1,1.,10.):
            s=[]
            for p in stable_names(set(self.prod[ids])):
                h=self.prod[ids]==p
                x=self.inputs[key]
                model=scaled_lr(C).fit(x[ids[~h]],self.labels(ids[~h]))
                s.append(f1_score(self.labels(ids[h]),model.predict(x[ids[h]]),labels=CLASSES,average="macro",zero_division=0))
            trials[C]=float(np.mean(s))
        c=max(trials,key=trials.get)
        return scaled_lr(c).fit(self.inputs[key][ids],self.labels(ids)),c

    def fit_branches(self,ids,old_v=None):
        mu,sd=scale_params(self.V,ids)
        if old_v is None:
            v=g.make_model("V_global").set_params(n_jobs=self.jobs).fit(design(self.V[ids],mu,sd),self.labels(ids))
        else:
            v=old_v["V_global"]
            if not np.array_equal(mu,old_v["mu"]) or not np.array_equal(sd,old_v["sd"]):
                raise ValueError("V fold normalization differs from the frozen archive")
        h,c=self.hfit(ids)
        return {"V":v,"H":h,"H_C":c,"mu":mu,"sd":sd,"H_index":self.h}

    def fit_case(self,tr,te,meta_folds,original_v=None,old_oof=None):
        if np.intersect1d(tr,te).size:
            raise ValueError("The held image is in training")
        oof=np.full((len(tr),6),np.nan)
        audits=[]
        for it,iv in meta_folds:
            a,b=tr[it],tr[iv]
            if np.intersect1d(a,b).size or np.intersect1d(b,te).size or np.isfinite(oof[iv]).any():
                raise ValueError("Training OOF is not disjoint or repeated")
            if old_oof is None:
                h=self.fit_branches(a)
                oof[iv]=blocks(h,self.V[b])
            else:
                hm,_=self.hfit(a)
                oof[iv]=np.column_stack([old_oof(tuple(b),tuple(a)),g.aligned(hm,self.inputs["H"][b])])
            audits.append({"fit_sha256":index_hash(a),"oof_sha256":index_hash(b),"n_fit":len(a),"n_oof":len(b),
                            "fit_products":";".join(stable_names(set(self.prod[a]))),
                            "oof_products":";".join(stable_names(set(self.prod[b])))})
        if not np.isfinite(oof).all():
            raise ValueError("OOF is incomplete")
        packet=self.fit_branches(tr,original_v)
        packet["fusion"]=historic_meta(oof,self.labels(tr))
        packet["train_sha256"]=index_hash(tr)
        packet["oof_memberships"]=audits
        packet["oof_block_sha256"]=__import__("hashlib").sha256(oof.astype("<f8").tobytes()).hexdigest()
        return packet

    def product_folds(self,ids):
        for p in stable_names(set(self.prod[ids])):
            same=self.prod[ids]==p
            yield np.flatnonzero(~same),np.flatnonzero(same)


def blocks(h,v):
    return np.column_stack([check_probs(g.aligned(h["V"],design(v,h["mu"],h["sd"]))),
                            check_probs(g.aligned(h["H"],v[:,[h["H_index"]]]))])


def predicts(h,v):
    z=blocks(h,v)
    return {"VH":check_probs(g.aligned(h["fusion"],z)),"V":z[:,:3],"H":z[:,3:]}


def array_predictions(bundle,ids,ps,exp,case,seed,split,tr):
    return pd.concat([make_prediction(bundle.clean.iloc[ids],p,m).assign(experiment=exp,case=case,seed=seed,split=split,
                       train_rows_sha256=index_hash(tr)) for m,p in ps.items()],ignore_index=True)


def known_assignment(bundle):
    mf=load_json(P5/"run_manifest.json")
    known=load_json(P5/"independent_verification.json")
    folder=P5.parent
    frozen=load_json(P5/"frozen_execution_manifest.json")["inputs"]
    candidate=next(Path(k) for k in frozen if Path(k).name=="outer_fold_assignments.csv")
    if not known["all_checks_passed"] or file_sha(candidate)!=mf["fold_assignment_sha256"]:
        raise ValueError("P5.2 fold assignment cannot be used")
    d=pd.read_csv(candidate).sort_values("row_index")
    for name,old in (("row_index","row_index"),("category","product"),("gt_group","true_label")):
        if not np.array_equal(d[name],bundle.clean[old]):
            raise ValueError("Known-product fold identities differ")
    f=P5/"clean_hacse_fivefold_predictions.csv"
    if file_sha(f)!=mf["input_prediction_sha256"]:
        raise ValueError("P5.2 predictions changed")
    q=pd.read_csv(f)
    a=q[q.method.eq("E4_V+O+D")].sort_values("sample_index")
    if len(a)!=1568 or not np.array_equal(a.image_sha256,bundle.clean.original_image_sha256) or \
           not np.array_equal(a.outer_fold,d.outer_test_fold):
        raise ValueError("P5.2 E4 baseline did not use these same tested images")
    return d.outer_test_fold.to_numpy(),a,{"p52_fold":file_sha(candidate),"p52_forecast":file_sha(f)}


def main_models():
    t=time.monotonic()
    b=load_bundle()
    ar=ArchivedBlocks(b)
    s=Readouts(b,6)
    fold,e4,h=known_assignment(b)
    out=ROOT/"main"
    out.mkdir(exist_ok=True)
    result=[]
    record=[]
    for v in sorted(np.unique(fold)):
        tr,te=np.flatnonzero(fold!=v),np.flatnonzero(fold==v)
        strata=np.array([f"{p}|{c}" for p,c in zip(s.prod[tr],s.labels(tr))])
        inner=StratifiedKFold(5,shuffle=True,random_state=int(181000+v)).split(tr,strata)
        arm=s.fit_case(tr,te,inner)
        q,_=s.hfit(tr,"Q")
        ps={**predicts(arm,s.V[te]),"Q":g.aligned(q,s.inputs["Q"][te]),
            "P52_E4":e4.iloc[te][P_COLS].to_numpy()}
        p=out/f"known_{v}.joblib"
        save_joblib(p,arm)
        record.append({"protocol":"known","split":str(v),"sha256":file_sha(p),"fit_rows":index_hash(tr),
                       "H_C":arm["H_C"],"held_n":len(te),"oof_inputs":arm["oof_memberships"]})
        result.append(array_predictions(b,te,ps,"known","full",0,str(v),tr))
        print(f"Known-product fold {v} complete at {time.monotonic()-t:.1f}s.",flush=True)
    f=load_listed(V4,V4/"evaluation/clean_all_scored_predictions.csv")
    v4=pd.read_csv(f).set_index(["method","row_index"])
    heads=frozen_heads()
    def cache(iv,it):
        take=np.asarray(iv)
        products=stable_names(set(s.prod[np.asarray(it)]))
        tgt=stable_names(set(s.prod[take]))
        if len(tgt)!=1 or len(products)!=3:
            raise ValueError("Unexpected historic V source OOF")
        return ar.older_held(products,tgt[0])[:,:3]
    for p in PRODUCTS:
        tr,te=np.flatnonzero(s.prod!=p),np.flatnonzero(s.prod==p)
        arms=s.fit_case(tr,te,s.product_folds(tr),original_v=heads[p],old_oof=cache)
        prob=predicts(arms,s.V[te])
        for new,old in (("V","V"),("H","CSAD_3C")):
            match=v4.loc[(old,te),:].reset_index()
            if not np.array_equal(match.original_image_sha256,b.clean.iloc[te].original_image_sha256) or \
                 not np.allclose(prob[new],match[P_COLS].to_numpy(),atol=1e-8,rtol=0):
                raise ValueError(f"LOPO {new} does not replay baseline on {p}")
        for meth in ("SALAD_CSAD_simple","G_frozen","VD","SALAD_3C","Cascade_3C",
                       "ResNet50_clean","DINOv2_L_SVM","CLIP_zeroshot","Qwen25VL3B_source_probe"):
            z=v4.loc[(meth,te),:].reset_index()
            if not np.array_equal(z.original_image_sha256,b.clean.iloc[te].original_image_sha256):
                raise ValueError("Reused V4 matched identity differs")
            prob[meth]=z[P_COLS].to_numpy()
        m=out/f"lopo_{p}.joblib"
        save_joblib(m,arms)
        record.append({"protocol":"lopo","split":p,"sha256":file_sha(m),"fit_rows":index_hash(tr),
                   "H_C":arms["H_C"],"held_n":len(te),"oof_inputs":arms["oof_memberships"]})
        result.append(array_predictions(b,te,prob,"lopo","full",0,p,tr))
        print(f"LOPO {p} complete at {time.monotonic()-t:.1f}s.",flush=True)
    commit(out/"fit_receipt.json",dump({"folds":record,"inputs":{**b.verified_inputs,**ar.files,**h,"v4_baselines":file_sha(f)}}))
    freeze(out,pd.concat(result,ignore_index=True),{"VP_only_and_H_only_archive_replayed_on_lopo":True,
                                                   "fit_receipt_sha256":file_sha(out/"fit_receipt.json")})


WORKER=None


def initialize():
    global WORKER
    WORKER=Readouts(load_bundle(),2)


def budget_trial(row):
    with threadpool_limits(limits=1):
        b=WORKER.b
        keys=(row["experiment"],str(row["case"]),int(row["seed"]),row["split"])
        exp,case,seed,split=keys
        folder=ROOT/exp/"trials"/f"{case}_{seed}_{split}"
        tr=np.fromstring(row["train_rows"],sep=";",dtype=np.int32)
        te=np.flatnonzero(WORKER.prod==split)
        if index_hash(tr)!=row["training_rows_sha256"] or split in WORKER.prod[tr] or len(te)!=row["scored_count"]:
            raise ValueError(f"Trial identity differs {keys}")
        if (folder/"freeze.json").exists():
            x=verified_forecasts(folder)
        else:
            a=WORKER.fit_case(tr,te,WORKER.product_folds(tr))
            x=array_predictions(b,te,predicts(a,WORKER.V[te]),*keys,tr)
            freeze(folder,x,{"source_rows_sha256":index_hash(tr),"H_C":a["H_C"],"oof":a["oof_memberships"]})
        return x,keys


def stress(stage,workers):
    t=time.monotonic()
    b=load_bundle()
    trials=b.trials[b.trials.experiment.eq(stage)]
    requires=60 if stage=="budget" else 75
    if len(trials)!=requires:
        raise ValueError("Incomplete fixed budget/imbalance settings")
    result=[]
    with ProcessPoolExecutor(max_workers=workers,initializer=initialize) as pool:
        tasks=[pool.submit(budget_trial,r) for r in trials.to_dict("records")]
        for i,f in enumerate(as_completed(tasks),1):
            x,k=f.result()
            result.append(x)
            print(f"{stage} {i}/{requires}: {k[1:]}, {time.monotonic()-t:.1f}s",flush=True)
    merged=pd.concat(result,ignore_index=True).sort_values(["case","seed","split","method","row_index"])
    freeze(ROOT/stage,merged,{"n_trials":requires,"source_membership_sha256":file_sha(SOURCE/"source_membership.csv")})


def leave_two():
    b=load_bundle()
    path=V7/"PREDICTIONS_LABEL_FREE.csv"
    if file_sha(path)!=load_json(V7/"PREDICTION_FREEZE.json")["predictions_sha256"]:
        raise ValueError("V7 T02 held archive changed")
    stored=pd.read_csv(path)
    stored=stored[stored.method.isin(["T02","R04"])]
    stored["split"]=["+".join(stable_names([a,b])) for a,b in zip(stored.nominal_outer_excluded,stored.inner_validation_product)]
    trials=b.trials[b.trials.experiment.eq("leave_two")]
    out=[]
    for job in trials.itertuples():
        train=train_rows(job)
        x=stored[stored.split.eq(job.split)]
        te=np.flatnonzero(b.clean["product"].isin(job.split.split("+")))
        for m,label in (("T02","VH"),("R04","V")):
            q=x[x.method.eq(m)].sort_values("row_index")
            if not np.array_equal(q.row_index,te) or not q.fit_rows_sha256.eq(index_hash(train)).all() or \
                    not np.array_equal(q.original_image_sha256,b.clean.iloc[te].original_image_sha256):
                raise ValueError("V7 and V4 paired LTPO membership differs")
            out.append(make_prediction(b.clean.iloc[te],q[P_COLS].to_numpy(),label).assign(experiment="leave_two",
                       case="3_sources",seed=0,split=job.split,train_rows_sha256=index_hash(train)))
    freeze(ROOT/"leave_two",pd.concat(out,ignore_index=True),{"n_pairs":len(trials),"v7_archive_sha256":file_sha(path),
       "source_membership_sha256":file_sha(SOURCE/"source_membership.csv"),"reuse_reason":"V7 T02 is the exact 3-source estimator."})
    print("Verified all 10 leave-two pairs against the signed source splits.",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",choices=["main","budget","imbalance","leave_two"],required=True)
    p.add_argument("--workers",type=int,default=5)
    args=p.parse_args()
    with threadpool_limits(limits=2):
        if args.stage=="main":
            main_models()
        elif args.stage=="leave_two":
            leave_two()
        else:
            stress(args.stage,args.workers)

