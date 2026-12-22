"""Portable input adapter for the original V+H reference run."""
import numpy as np
import pandas as pd

from .features import descriptor
from .models import CLASSES, PRODUCTS
from .readouts import Bundle, Readouts, predicts


def predict_split(features, products, labels, held_out, jobs=4):
    """Return row indices and V, H and VH probabilities for one LOPO or L2PO split.

    Use the original five product identifiers. Labels of the held-out products
    may be missing. This adapter uses the reference RF seed 4201.
    """
    x = np.asarray(features, dtype=np.float32)
    product = np.asarray(products, dtype=str)
    y = np.asarray(labels, dtype=object)
    if x.ndim != 2 or x.shape[1] != 93 or not np.isfinite(x).all():
        raise ValueError("Expected a finite array of shape (n, 93)")
    if product.shape != (len(x),) or y.shape != (len(x),):
        raise ValueError("Features, products and labels must be row-aligned")
    if set(product) != set(PRODUCTS):
        raise ValueError(f"Expected the five product IDs {PRODUCTS}")
    targets = [held_out] if isinstance(held_out, str) else list(held_out)
    if len(targets) not in (1, 2) or len(set(targets)) != len(targets) or not set(targets) <= set(PRODUCTS):
        raise ValueError("Hold out one or two distinct product IDs")
    mask = np.isin(product, targets)
    train, test = np.flatnonzero(~mask), np.flatnonzero(mask)
    for source in set(product[train]):
        if set(y[product == source]) != set(CLASSES):
            raise ValueError(f"Expected all three diagnostic classes for source product {source}")
    y = y.copy()
    y[test] = None
    frame = pd.DataFrame({"product": product, "true_label": y})
    bundle = Bundle(clean=frame, arrays={"V": x}, idx={"A": 1, "Gs": 2, "C": 3, "H": 10},
                    trials=pd.DataFrame(), csad_branches={}, verified_inputs={}, csad_audit=[])
    reader = Readouts(bundle, jobs=jobs)
    packet = reader.fit_case(train, test, reader.product_folds(train))
    return test, predicts(packet, x[test])
