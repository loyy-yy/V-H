"""Original V and H readouts and product-wise OOF fusion, with local imports."""
import hashlib
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import models as g
from .models import CLASSES, PRODUCTS


def sha(data):
    return hashlib.sha256(data).hexdigest()


def index_hash(values):
    return sha(np.asarray(values,dtype="<i4").tobytes())


def stable_names(group):
    names=tuple(p for p in PRODUCTS if p in group)
    if len(names)!=len(set(group)):
        raise ValueError(f"Unregistered product membership: {group}")
    return names


@dataclass(frozen=True)
class Bundle:
    clean: pd.DataFrame
    arrays: dict
    idx: dict
    trials: pd.DataFrame
    csad_branches: dict
    verified_inputs: dict
    csad_audit: list

    def labels(self, indices, permitted):
        if not set(self.clean["product"].to_numpy()[indices]).issubset(permitted):
            raise ValueError("Label access outside the fitted source product set")
        return self.clean["true_label"].to_numpy()[indices]


def scale_params(V, rows):
    mean = V[rows].mean(0)
    sd = V[rows].std(0, ddof=1)
    return mean, np.where((~np.isfinite(sd)) | (sd < 1e-8), 1.0, sd)


def design(raw, mu, sd):
    return np.concatenate([raw, (raw - mu) / sd], axis=1).astype(np.float32)


def scaled_lr(c=1.0):
    return make_pipeline(StandardScaler(),LogisticRegression(C=c,class_weight="balanced",max_iter=4000,random_state=4210))


def historic_meta(x,y):
    return LogisticRegression(C=1.0,class_weight="balanced",max_iter=4000,random_state=4210).fit(x,y)


def check_probs(p):
    if (p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all() or np.any(p<0) or
            not np.allclose(p.sum(1),1,atol=1e-9,rtol=0)):
        raise ValueError("Invalid probabilities")
    return p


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
