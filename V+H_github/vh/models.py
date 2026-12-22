"""Classifier factory and class order from run_g_replay.py."""
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


PRODUCTS = ["breakfast_box", "juice_bottle", "pushpins", "screw_bag", "splicing_connectors"]


CLASSES = ["normal", "logical", "structural"]


def aligned(model, x):
    p = model.predict_proba(x)
    out = np.zeros((len(x), 3), dtype=np.float64)
    for j, c in enumerate(model.classes_):
        out[:, CLASSES.index(str(c))] = p[:, j]
    return out


def make_model(branch):
    if branch == "V_global":
        return RandomForestClassifier(n_estimators=400, class_weight="balanced", min_samples_leaf=1,
                                      random_state=4201, n_jobs=4)
    if branch == "O":
        return ExtraTreesClassifier(n_estimators=500, class_weight="balanced", min_samples_leaf=1,
                                    random_state=4202, n_jobs=4)
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced",
                                                              max_iter=4000, random_state=4203))
