"""Repeat frozen V+H LOPO with only the V random forest's seed varied."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "spl_vh_ablation_external_20261210"))
from run_lopo import PAPER, V10, aligned, check_frame, pack_hash, read_json, signed, verify
from run_vh import (
    ArchivedBlocks, CLASSES, METADATA, P_COLS, PRODUCTS, Readouts, blocks, commit, design,
    dump, file_sha, g, historic_meta, index_hash, load_bundle, make_prediction,
    scale_params, stable_names, write_csv,
)
from score_phase1 import LABEL, NAMES, metric_table

SEEDS = (42, 123, 3407, 4201, 2026)
BASE = 4201
METRICS = ("accuracy", "macro_f1", "f1_normal", "f1_logical", "f1_structural")
NAMES_EN = ("Accuracy", "Macro-F1", "Normal-F1", "Logical-F1", "Structural-F1")


@dataclass(frozen=True)
class SourceDesign:
    training: np.ndarray
    train_labels: np.ndarray
    eligible_for_prediction: np.ndarray
    inference: np.ndarray


@dataclass(frozen=True)
class OuterFold:
    held: str
    train: np.ndarray
    test: np.ndarray
    sources: tuple
    inner_designs: tuple
    source_h: np.ndarray
    target_h: np.ndarray


def load_archive():
    lock = read_json(signed(V10, "PREDICTION_FREEZE.json"))
    pred_path = verify(V10 / "PREDICTIONS_LABEL_FREE.csv", lock["predictions_sha256"])
    oof_path = verify(V10 / "oof_input_probabilities.csv", lock["calculated_oof_sha256"])
    input_lock = read_json(verify(V10 / "INPUT_LOCK.json", lock["input_lock_sha256"]))
    schema = g.FEATURES.with_name("feature_bundle_provenance.json")
    files = {Path(k): v for k, v in input_lock["verified_files"].items()}
    for path in (g.FEATURES, schema):
        verify(path, files[path])
    rb = Readouts(load_bundle())
    if (rb.V.shape != (1568, 93) or rb.b.clean.sample_key.nunique() != 1568
            or rb.b.clean.original_image_sha256.nunique() != 1568
            or rb.b.clean.true_label.value_counts().to_dict() != {"normal": 575, "logical": 561, "structural": 432}):
        raise ValueError("Frozen LOPO identities or labels differ")
    pred = pd.read_csv(pred_path, dtype={"split": str}, float_precision="round_trip")
    pred = pred.loc[pred.experiment.eq("lopo") & pred.method.isin(("VH", "V", "CSAD_3C"))]
    for method in ("VH", "V", "CSAD_3C"):
        rows = pred.loc[pred.method.eq(method)].sort_values("row_index")
        check_frame(rb.b.clean, rows)
        if len(rows) != 1568 or not rows["split"].eq(rows["product"]).all():
            raise ValueError("Frozen prediction split changed")
    oof = pd.read_csv(oof_path, float_precision="round_trip")
    if len(oof) != 6272 or oof.duplicated(["outer_held", "row_index"]).any():
        raise ValueError("Frozen H OOF scope differs")
    evidence = {str(p): file_sha(p) for p in (pred_path, oof_path, g.FEATURES, schema)}
    return rb, pred, oof, evidence


def prepare_folds(rb, pred, oof):
    archived = ArchivedBlocks(rb.b)
    prior = PAPER / "hacse_vh_complete_evaluation"
    hcols = [f"pH_{name}" for name in CLASSES]
    source_designs, folds, audits = {}, [], []
    all_rows = np.arange(len(rb.V))

    def design_for(rows):
        sources = tuple(stable_names(set(rb.prod[rows])))
        if sources not in source_designs:
            mean, sd = scale_params(rb.V, rows)
            unseen = np.setdiff1d(all_rows, rows)
            source_designs[sources] = SourceDesign(
                design(rb.V[rows], mean, sd), rb.labels(rows), unseen,
                design(rb.V[unseen], mean, sd),
            )
        return sources

    for held in PRODUCTS:
        train = np.flatnonzero(rb.prod != held)
        test = np.flatnonzero(rb.prod == held)
        sources = design_for(train)
        ckpt_path = signed(prior, f"main/lopo_{held}.joblib")
        ckpt = joblib.load(ckpt_path)
        if ckpt["train_sha256"] != index_hash(train) or ckpt["V"].random_state != BASE:
            raise ValueError("Frozen original model seed or source membership differs")
        mu, sd = scale_params(rb.V, train)
        if not np.array_equal(mu, ckpt["mu"]) or not np.array_equal(sd, ckpt["sd"]):
            raise ValueError("Same seed study requires the exact original V standardization")
        original_oof = np.full((len(train), 6), np.nan)
        pairs, inner_checks = [], []
        for fit_pos, val_pos in rb.product_folds(train):
            fit, val = train[fit_pos], train[val_pos]
            val_product = rb.prod[val[0]]
            inner_sources = design_for(fit)
            if held in inner_sources or val_product in inner_sources or len(inner_sources) != 3:
                raise ValueError("Outer or OOF validation products appeared in an inner fit")
            q = oof.loc[oof.outer_held.eq(held) & oof.oof_held.eq(val_product)].sort_values("row_index")
            check_frame(rb.b.clean.iloc[val], q)
            if not q.source_rows_sha256.eq(index_hash(fit)).all() or not q.source_products.eq(";".join(inner_sources)).all():
                raise ValueError("Archived H OOF role mismatch")
            original_oof[val_pos, :3] = archived.older_held(inner_sources, val_product)[:, :3]
            original_oof[val_pos, 3:] = q[hcols].to_numpy()
            pairs.append((inner_sources, val_pos))
            inner_checks.append({"validation_product": val_product, "training_products": inner_sources,
                                 "fit_rows_sha256": index_hash(fit), "validation_rows_sha256": index_hash(val)})
        digest = pack_hash(original_oof)
        if not np.isfinite(original_oof).all() or digest != ckpt["oof_block_sha256"]:
            raise ValueError("Original six-column OOF inputs were not reproduced bit-for-bit")
        q = pred.loc[pred.split.eq(held)].sort_values("row_index")
        target_h = q.loc[q.method.eq("CSAD_3C"), P_COLS].to_numpy()
        target_v = q.loc[q.method.eq("V"), P_COLS].to_numpy()
        target_vh = q.loc[q.method.eq("VH"), P_COLS].to_numpy()
        base_blocks = blocks(ckpt, rb.V[test])
        replay = aligned(ckpt["fusion"], base_blocks)
        for expected, actual in ((target_vh, replay), (target_v, base_blocks[:, :3]), (target_h, base_blocks[:, 3:])):
            if not np.allclose(expected, actual, atol=1e-12, rtol=0):
                raise ValueError("A frozen baseline cannot be replayed with the verified data")
        folds.append(OuterFold(held, train, test, sources, tuple(pairs), original_oof[:, 3:], target_h))
        audits.append({"outer_held": held, "source_products": sources, "source_count": len(train),
                       "query_count": len(test), "training_rows_sha256": index_hash(train),
                       "query_rows_sha256": index_hash(test), "base_checkpoint_sha256": file_sha(ckpt_path),
                       "base_original_oof_sha256": digest, "inner_folds": inner_checks})
    if len(source_designs) != 15:
        raise ValueError("Unexpected number of distinct source memberships")
    return source_designs, folds, audits


def fit_seed(seed, rb, source_designs, folds):
    cache, outputs, audits = {}, [], []

    def forecaster(sources):
        if sources not in cache:
            inputs = source_designs[sources]
            model = g.make_model("V_global").set_params(random_state=seed)
            model.fit(inputs.training, inputs.train_labels)
            probabilities = np.full((len(rb.V), 3), np.nan)
            probabilities[inputs.eligible_for_prediction] = aligned(model, inputs.inference)
            cache[sources] = probabilities
        return cache[sources]

    for fold in folds:
        p_v = np.full((len(fold.train), 3), np.nan)
        for inner_sources, pos in fold.inner_designs:
            p_v[pos] = forecaster(inner_sources)[fold.train[pos]]
        z = np.column_stack([p_v, fold.source_h])
        if not np.isfinite(z).all():
            raise ValueError("OOF source V/H probabilities incomplete")
        fit = historic_meta(z, source_designs[fold.sources].train_labels)
        tst = np.column_stack([forecaster(fold.sources)[fold.test], fold.target_h])
        p = aligned(fit, tst)
        q = make_prediction(rb.b.clean.iloc[fold.test], p, "VH").assign(
            experiment="lopo", split=fold.held, seed=seed)
        outputs.append(q)
        audits.append({"seed": seed, "held": fold.held, "source_oof_sha256": pack_hash(z),
                       "source_H_sha256": pack_hash(fold.source_h), "target_H_sha256": pack_hash(fold.target_h)})
        print(f"Seed {seed}, held {fold.held}: {len(q)} predictions", flush=True)
    if len(cache) != 15:
        raise ValueError("Every seed requires five outer and ten distinct inner RF fits")
    return pd.concat(outputs, ignore_index=True), audits


def score(rb, path, freeze):
    forecast = pd.read_csv(verify(path, freeze["predictions_sha256"]), float_precision="round_trip")
    stats = rb.b.clean[METADATA + ["true_label"]]
    q = forecast.merge(stats, on=METADATA, validate="many_to_one")
    if len(q) != 7840 or set(q.seed) != set(SEEDS) or q.duplicated(["seed", "row_index"]).any():
        raise ValueError("Unexpected seed cohort after scoring")
    for _, p in q.groupby("seed"):
        check_frame(rb.b.clean, p.sort_values("row_index"))
        if not p["split"].eq(p["product"]).all():
            raise ValueError("Outer test membership differs between seeds")
    q["truth"] = q.true_label.map(LABEL).astype(int)
    q["decision"] = q.prediction.map(LABEL).astype(int)
    summary, products, _ = metric_table(q, ["experiment", "seed"])
    original = pd.read_csv(signed(V10, "tables/main_metrics.csv"))
    orig = original.loc[original.method.eq("VH") & original.experiment.eq("lopo"), NAMES].to_numpy()
    seed4201 = summary.loc[summary.seed.eq(BASE), NAMES].to_numpy()
    if orig.shape != seed4201.shape or not np.allclose(orig, seed4201, atol=1e-12, rtol=0):
        raise ValueError("Frozen baseline metrics do not match the published LOPO record")
    summary = summary.set_index("seed").loc[list(SEEDS)].reset_index()
    table = summary[list(METRICS)]
    aggregate = pd.DataFrame({
        "metric": METRICS, "mean": table.mean().to_numpy(),
        "sample_std": table.std(ddof=1).to_numpy(), "minimum": table.min().to_numpy(),
        "maximum": table.max().to_numpy(), "runs": len(table),
    })
    decisions = q.pivot(index=["product", "row_index"], columns="seed", values="prediction")
    differences = [{"seed": seed, "changed_vs_4201": int(decisions[seed].ne(decisions[BASE]).sum()),
                    "matched_queries": len(decisions)} for seed in SEEDS]
    for name, data in (("metrics_by_seed", summary), ("metrics_by_product", products),
                       ("seed_mean_std", aggregate), ("decision_changes", pd.DataFrame(differences))):
        write_csv(OUT / f"{name}.csv", data)
    return summary, aggregate


def report(summary, aggregate):
    cols = ("Random seed", *NAMES_EN)
    lines = [
        "# V+H LOPO 随机种子稳定性",
        "",
        "五个种子使用相同的 1,568 张 MVTec LOCO AD 查询图像与五个产品级留出折。在每个新种子下，"
        "V 分支外折随机森林和用于生成源产品折外概率的内层随机森林均使用该种子。"
        "融合层使用对应的 V 折外概率及冻结的 H 折外概率重新拟合，保留原类平衡逻辑回归及固定参数。"
        "4201 使用原冻结预测并逐图复核。 [实验协议](RF_SEED_PROTOCOL.json) · [预测核验](RF_SEED_PREDICTION_FREEZE.json)",
        "",
        "每列以百分比计。先在各留出产品上计分，再对五个产品等权平均。Mean ± Std. 对五个种子的分数"
        "计算均值与样本标准差，标准差以百分点计。",
        "",
        "| " + " | ".join(cols) + " |",
        "| --- | " + " | ".join(["---:"] * len(METRICS)) + " |",
    ]
    for row in summary.itertuples(index=False):
        name = f"{row.seed}（原始配置）" if row.seed == BASE else str(row.seed)
        values = [f"{100*getattr(row, metric):.2f}" for metric in METRICS]
        lines.append("| " + " | ".join([name, *values]) + " |")
    means = [f"{100*r.mean:.2f} ± {100*r.sample_std:.2f}" for r in aggregate.itertuples(index=False)]
    lines.append("| **Mean ± Std.** | " + " | ".join(means) + " |")
    a = aggregate.set_index("metric").loc["macro_f1"]
    l = aggregate.set_index("metric").loc["f1_logical"]
    lines.extend(["",
        f"五次 Macro-F1 在 {100*a.minimum:.2f}% 至 {100*a.maximum:.2f}% 之间，样本标准差为 "
        f"{100*a.sample_std:.2f} 个百分点。Logical F1 在 {100*l.minimum:.2f}% 至 {100*l.maximum:.2f}% 之间。",
        "",
        "- [每个种子的完整指标](metrics_by_seed.csv) · [逐产品指标](metrics_by_product.csv) · [汇总统计](seed_mean_std.csv)",
        "- [相对 4201 的判定变化](decision_changes.csv) · [逐图无标签预测](RF_SEED_PREDICTIONS_LABEL_FREE.csv) · [复现脚本](run_rf_seed_stability.py)",
        "",
    ])
    (OUT / "VH_LOPO_随机种子稳定性.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    rb, pred, oof, inputs = load_archive()
    source_designs, folds, fold_audits = prepare_folds(rb, pred, oof)
    protocol = {
        "seeds": SEEDS, "original_seed": BASE, "held_out_protocol": "Five-product LOPO, original 1568 queries.",
        "variable": "random_state of the original 400-tree V random forest on every applicable inner and outer fit",
        "fixed": "Same V93 plus source standardization, frozen H posteriors, original class-balanced fusion LR",
        "fit": "For each new seed, fit five outer RFs and ten unique source-only inner RFs. Refit only the fusion coefficients on their six-column OOF predictions.",
        "statistics": "Product-equal means; sample standard deviation across five seeds, ddof=1.",
        "input_sha256": inputs, "fold_memberships": fold_audits,
    }
    protocol_path = OUT / "RF_SEED_PROTOCOL.json"
    commit(protocol_path, dump(protocol))
    print("Verified all five original models and source H OOF hashes; fitting the four additional seeds", flush=True)
    seeds = [seed for seed in SEEDS if seed != BASE]
    with threadpool_limits(limits=2), ThreadPoolExecutor(max_workers=2) as pool:
        new = list(pool.map(lambda seed: fit_seed(seed, rb, source_designs, folds), seeds))
    baseline = pred.loc[pred.method.eq("VH")].assign(seed=BASE)
    forecast = pd.concat([baseline, *[r[0] for r in new]], ignore_index=True)
    if len(forecast) != 7840 or "true_label" in forecast or forecast.duplicated(["seed", "row_index"]).any():
        raise ValueError("Incomplete or non-label-free inference file")
    path = OUT / "RF_SEED_PREDICTIONS_LABEL_FREE.csv"
    write_csv(path, forecast.sort_values(["seed", "row_index"]))
    freeze = {
        "created": datetime.now().astimezone().isoformat(), "rows": len(forecast),
        "predictions_sha256": file_sha(path), "protocol_sha256": file_sha(protocol_path),
        "code_sha256": file_sha(Path(__file__)), "new_source_only_RF_fits": len(seeds)*len(source_designs),
        "new_source_only_meta_fits": len(seeds)*len(folds), "original_seed_replayed": BASE,
        "new_seed_oof_audit": [item for _, audits in new for item in audits],
    }
    commit(OUT / "RF_SEED_PREDICTION_FREEZE.json", dump(freeze))
    summary, aggregate = score(rb, path, freeze)
    report(summary, aggregate)
    print(summary[["seed", *METRICS]].round(6).to_string(index=False), flush=True)
    print(aggregate.round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
