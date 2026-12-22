"""V+H feature assembly from upstream responses."""
import numpy as np
from PIL import Image

from . import statistics


def norm_map(values):
    values = np.asarray(values, dtype=np.float32)
    lower, upper = float(values.min()), float(values.max())
    if upper - lower < 1e-8:
        return np.zeros_like(values)
    return ((values - lower) / (upper - lower + 1e-8)).astype(np.float32)


def salad_feature_row(rgb, scores, image_response, composition_response, statistics):
    """Reproduce the 92 SALAD/RGB columns in P5.2, before the CSAD H column is joined."""
    image_response = np.asarray(image_response, dtype=np.float16)
    composition_response = np.asarray(composition_response, dtype=np.float16)
    for response in (image_response, composition_response):
        if response.shape != (256, 256) or not np.isfinite(response).all():
            raise ValueError("Expected finite 256x256 SALAD response")
    comp = norm_map(composition_response)
    fused = norm_map(norm_map(image_response) + comp)

    def resize_heatmap(heatmap):
        image = Image.fromarray((heatmap * 255).astype(np.uint8))
        return np.asarray(image.convert("L").resize((64, 64)), dtype=np.float32) / 255.0

    width, height = rgb.size
    y, x = np.unravel_index(int(np.argmax(fused)), fused.shape)
    center_x = int((x + 0.5) * width / fused.shape[1])
    center_y = int((y + 0.5) * height / fused.shape[0])
    crop_size = int(max(64, min(width, height) * 0.42))
    right = min(width, max(0, center_x - crop_size // 2) + crop_size)
    bottom = min(height, max(0, center_y - crop_size // 2) + crop_size)
    crop = rgb.crop((max(0, right - crop_size), max(0, bottom - crop_size), right, bottom))
    crop96 = np.asarray(crop.convert("RGB").resize((96, 96)), dtype=np.float32) / 255.0

    image_score = float(scores["salad_v_image_score"])
    composition_score = float(scores["salad_o_composition_score"])
    mahalanobis = float(scores["salad_mahalanobis_score"])
    total = image_score + mahalanobis + composition_score
    denominator = total + 1e-8
    features = {
        "salad_score": total,
        "salad_score_img": image_score,
        "salad_score_mah": mahalanobis,
        "salad_score_comp": composition_score,
        "salad_img_ratio": image_score / denominator,
        "salad_mah_ratio": mahalanobis / denominator,
        "salad_comp_ratio": composition_score / denominator,
        "salad_comp_minus_img": composition_score - image_score,
        "salad_mah_minus_img": mahalanobis - image_score,
        "salad_comp_minus_mah": composition_score - mahalanobis,
    }
    features.update(statistics.gray_stats(resize_heatmap(fused), "hm"))
    features.update(statistics.gray_stats(resize_heatmap(comp), "comp_hm"))
    features.update(statistics.crop_stats(crop96, "crop"))
    return features


def descriptor(rgb, scores, image_response, composition_response, h):
    """Package the original 92 values and calibrated CSAD score in training order."""
    row = salad_feature_row(rgb, scores, image_response, composition_response, statistics)
    names = list(row)
    names.insert(10, "h")
    row["h"] = float(h)
    values = np.asarray([row[key] for key in names], dtype=np.float32)
    if values.shape != (93,) or not np.isfinite(values).all():
        raise ValueError("Expected 93 finite feature values")
    return values, tuple(names)
