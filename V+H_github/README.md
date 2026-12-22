# Cross-Product Industrial Anomaly Diagnosis via Heterogeneous Dual Readouts

This partial source release contains the downstream V+H classifier and the feature statistics used to construct its 93-dimensional input. It assumes precomputed SALAD responses and calibrated CSAD scores. The upstream detectors, their training assets, images, cached features and fitted weights are outside this release.

## Source layout

- [vh/](vh/) packages the original feature statistics, classifiers, standardization and product-wise out-of-fold (OOF) fusion code. The two entry points `descriptor` and `predict_split` are small adapters for use outside the experiment directory.
- [original/](original/) contains unmodified research scripts. `run_vh.py` implements the readouts and fusion. `run_rf_seed_stability.py` repeats LOPO across five seeds. `fit.py` and `evaluate_frozenD.py` train and evaluate the main comparisons. These archival scripts depend on the full research workspace and its frozen caches. Use the `vh` package for standalone work.

## Prepare the inputs

Use Python 3.10 and install the dependencies with `python -m pip install -r requirements.txt`. Run Python from the repository root.

For each image, call `vh.descriptor(rgb, scores, image_response, composition_response, h)`. It returns a float32 vector and the ordered feature names. Supply a PIL RGB image at its original resolution, the two 256 × 256 response arrays, and a dictionary with keys `salad_v_image_score`, `salad_o_composition_score` and `salad_mahalanobis_score`. The scalar `h` is the sum of the calibrated PH and LGST scores. It occupies column 10 using zero-based indexing.

Stack rows in the same order as the product and label arrays. Product IDs are `breakfast_box`, `juice_bottle`, `pushpins`, `screw_bag` and `splicing_connectors`. Source labels are `normal`, `logical` and `structural`. Held-out labels can be `None`.

## Run a product split

With a prepared feature matrix `X` of shape (n, 93) and aligned arrays `products` and `labels`, use the following example.

```python
import numpy as np
import vh

rows, probabilities = vh.predict_split(X, products, labels, held_out="pushpins")
predictions = np.asarray(vh.CLASSES)[probabilities["VH"].argmax(axis=1)]
```

Pass a pair such as `("pushpins", "screw_bag")` for leave-two-products-out evaluation. Each output row corresponds to the original index in `rows`. Keys `V`, `H` and `VH` return class probabilities in Normal, Logical, Structural order.

The adapter uses the reference random forest seed 4201. Its predictions were checked against the archived reference run for all five single-product and ten two-product splits. The paper's primary stochastic results average five seeds (42, 123, 3407, 4201 and 2026).
