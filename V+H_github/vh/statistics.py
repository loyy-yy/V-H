"""Map and local RGB statistics from evaluate_salad_csad_fusion_pipeline.py."""
import numpy as np


def gray_stats(arr, prefix):
    if arr is None:
        keys = ["mean", "std", "max", "p99", "p95", "p90", "top1", "top5", "area30", "area50", "area70", "entropy", "center_y", "center_x"]
        d = {f"{prefix}_{k}": np.nan for k in keys}
        for iy in range(4):
            for ix in range(4):
                d[f"{prefix}_grid{iy}{ix}_mean"] = np.nan
        return d

    x = arr.astype(np.float32)
    flat = x.reshape(-1)
    flat_sorted = np.sort(flat)
    eps = 1e-8

    yy, xx = np.indices(x.shape)
    mass = float(x.sum()) + eps
    cy = float((yy * x).sum() / mass / max(x.shape[0] - 1, 1))
    cx = float((xx * x).sum() / mass / max(x.shape[1] - 1, 1))

    p = flat / (float(flat.sum()) + eps)
    entropy = float(-(p * np.log(p + eps)).sum() / np.log(len(p) + eps))

    d = {
        f"{prefix}_mean": float(flat.mean()),
        f"{prefix}_std": float(flat.std()),
        f"{prefix}_max": float(flat.max()),
        f"{prefix}_p99": float(np.quantile(flat, 0.99)),
        f"{prefix}_p95": float(np.quantile(flat, 0.95)),
        f"{prefix}_p90": float(np.quantile(flat, 0.90)),
        f"{prefix}_top1": float(flat_sorted[-max(1, int(len(flat) * 0.01)):].mean()),
        f"{prefix}_top5": float(flat_sorted[-max(1, int(len(flat) * 0.05)):].mean()),
        f"{prefix}_area30": float((flat >= 0.30).mean()),
        f"{prefix}_area50": float((flat >= 0.50).mean()),
        f"{prefix}_area70": float((flat >= 0.70).mean()),
        f"{prefix}_entropy": entropy,
        f"{prefix}_center_y": cy,
        f"{prefix}_center_x": cx,
    }

    h, w = x.shape
    for iy in range(4):
        for ix in range(4):
            y0 = int(h * iy / 4)
            y1 = int(h * (iy + 1) / 4)
            x0 = int(w * ix / 4)
            x1 = int(w * (ix + 1) / 4)
            cell = x[y0:y1, x0:x1]
            d[f"{prefix}_grid{iy}{ix}_mean"] = float(cell.mean()) if cell.size else 0.0
    return d


def crop_stats(arr, prefix):
    keys = []
    for ch in ["r", "g", "b", "gray"]:
        keys += [f"{ch}_mean", f"{ch}_std", f"{ch}_p90", f"{ch}_p10"]
    keys += ["edge_mean", "edge_p90", "saturation_proxy", "rg_diff", "rb_diff", "gb_diff"]
    if arr is None:
        return {f"{prefix}_{k}": np.nan for k in keys}

    x = arr.astype(np.float32)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    gray = 0.299 * r + 0.587 * g + 0.114 * b

    d = {}
    for name, ch in [("r", r), ("g", g), ("b", b), ("gray", gray)]:
        flat = ch.reshape(-1)
        d[f"{prefix}_{name}_mean"] = float(flat.mean())
        d[f"{prefix}_{name}_std"] = float(flat.std())
        d[f"{prefix}_{name}_p90"] = float(np.quantile(flat, 0.90))
        d[f"{prefix}_{name}_p10"] = float(np.quantile(flat, 0.10))

    gy = np.zeros_like(gray)
    gx = np.zeros_like(gray)
    gy[1:-1, :] = gray[2:, :] - gray[:-2, :]
    gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
    edge = np.sqrt(gx * gx + gy * gy)

    d[f"{prefix}_edge_mean"] = float(edge.mean())
    d[f"{prefix}_edge_p90"] = float(np.quantile(edge.reshape(-1), 0.90))
    d[f"{prefix}_saturation_proxy"] = float((np.maximum.reduce([r, g, b]) - np.minimum.reduce([r, g, b])).mean())
    d[f"{prefix}_rg_diff"] = float((r - g).mean())
    d[f"{prefix}_rb_diff"] = float((r - b).mean())
    d[f"{prefix}_gb_diff"] = float((g - b).mean())
    return d
