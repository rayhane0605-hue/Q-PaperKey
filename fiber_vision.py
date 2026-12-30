"""
وحدة تحليل الألياف المجهرية للورق (Fiber Vision) — دور صهيب.

تعتمد على المعالجة التقليدية للصور (Traditional Computer Vision):
- تحميل الصورة وفحص سلامتها وأبعادها.
- تحسين التباين (CLAHE عند الحاجة) وإزالة الضوضاء.
- التعتيم التكيفي أو Otsu والعمليات المورفولوجية.
- الهيكلة (Skeletonization) عبر skimage إن توفرت أو خوارزمية Zhang-Suen المدمجة.
- استخراج خصائص كل ليفة: الطول التقديري، العرض التقديري، الزاوية/الاتجاه، المركز [x, y].

ملاحظات علمية:
- وحدة القياس الافتراضية هي البكسل (pixels). لا تُحوّل القيم إلى ميكرومتر دون معايرة المجهر.
- طول الـ Skeleton لا يساوي دائماً الطول الفيزيائي الحقيقي، والألياف المتشابكة قد تظهر كعنصر واحد.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from config.settings import (
    MIN_FIBER_AREA_PX,
    MIN_FIBER_LENGTH_PX,
    MIN_FIBERS_REQUIRED,
)
from utils.helpers import normalize_image_input
from utils.validators import ValidationError, validate_image_dimensions

try:
    from skimage.morphology import skeletonize as _skimage_skeletonize  # type: ignore
    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False


class FiberVisionError(ValueError):
    """خطأ واضح يُرفع عندما تكون الصورة غير صالحة أو غير قابلة لتحليل الألياف."""


def _zhang_suen_skeletonize(binary_01: np.ndarray) -> np.ndarray:
    """
    تنفيذ سريع لخوارزمية Zhang-Suen للترقيق المورفولوجي (Skeletonization)
    باستخدام NumPy فقط (يعمل حتى دون scikit-image).
    """
    img = (binary_01 > 0).astype(np.uint8)
    # حواف صفرية لتفادي الخروج عن الحدود
    img = np.pad(img, 1, mode="constant", constant_values=0)

    changed = True
    max_iters = 200
    iters = 0
    while changed and iters < max_iters:
        iters += 1
        changed = False
        for step in (0, 1):
            p2 = img[:-2, 1:-1]
            p3 = img[:-2, 2:]
            p4 = img[1:-1, 2:]
            p5 = img[2:, 2:]
            p6 = img[2:, 1:-1]
            p7 = img[2:, :-2]
            p8 = img[1:-1, :-2]
            p9 = img[:-2, :-2]
            center = img[1:-1, 1:-1]

            neighbors = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            transitions = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )

            cond_base = (center == 1) & (neighbors >= 2) & (neighbors <= 6) & (transitions == 1)
            if step == 0:
                cond_step = ((p2 * p4 * p6) == 0) & ((p4 * p6 * p8) == 0)
            else:
                cond_step = ((p2 * p4 * p8) == 0) & ((p2 * p6 * p8) == 0)

            to_remove = cond_base & cond_step
            if np.any(to_remove):
                center[to_remove] = 0
                changed = True

    return (img[1:-1, 1:-1] * 255).astype(np.uint8)


def _compute_skeleton(binary_255: np.ndarray) -> np.ndarray:
    """حساب الهيكل العظمي (Skeleton) لصورة ثنائية (0 أو 255)."""
    if HAS_SKIMAGE:
        skel = _skimage_skeletonize(binary_255 > 0)
        return (skel.astype(np.uint8) * 255)
    return _zhang_suen_skeletonize(binary_255)


def load_image(image_path: str | Path | bytes | Any) -> np.ndarray:
    """
    تحميل صورة من مسار ملف أو بايتات أو كائن ملف (مثل Streamlit UploadedFile).

    يرجع مصفوفة NumPy بصيغة BGR (OpenCV) أو يرفع FiberVisionError عند عدم الصلاحية.
    """
    try:
        raw_bytes, filename = normalize_image_input(image_path)
    except ValidationError as exc:
        raise FiberVisionError(str(exc)) from exc

    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise FiberVisionError(
            f"تعذّر فك ترميز الصورة ({filename}). تأكد من أنها ملف صورة سليم وغير تالف."
        )

    h, w = image.shape[:2]
    try:
        validate_image_dimensions(h, w)
    except ValidationError as exc:
        raise FiberVisionError(str(exc)) from exc

    return image


def _ensure_fibers_foreground(binary_255: np.ndarray) -> np.ndarray:
    """
    التأكد من أن الألياف هي البكسلات البيضاء (255) والخلفية سوداء (0).
    عادةً ما تشغل الخلفية نسبة أكبر من المساحة.
    """
    white_ratio = float(np.count_nonzero(binary_255)) / float(binary_255.size)
    if white_ratio > 0.5:
        return cv2.bitwise_not(binary_255)
    return binary_255


def preprocess_image(image: np.ndarray) -> dict[str, np.ndarray | float | bool]:
    """
    معالجة الصورة المجهرية لإبراز الألياف وعزلها عن الخلفية والضوضاء:
    1. التحويل إلى تدرج رمادي وفحص التباين.
    2. تطبيق CLAHE عند انخفاض التباين المحلي.
    3. إزالة الضوضاء (Gaussian Blur خفيف).
    4. التعتيم (Otsu) مع ضبط القطبية تلقائياً.
    5. عمليات مورفولوجية (Open/Close) لتنظيف النقاط الصغيرة.
    6. حساب الهيكل العظمي (Skeleton) وخريطة المسافة (Distance Transform).
    """
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise FiberVisionError("الصورة المدخلة للمعالجة فارغة أو غير صالحة.")

    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 2:
        gray = image.copy()
    else:
        raise FiberVisionError("صيغة أبعاد الصورة غير مدعومة (مطلوب رمادي أو RGB/BGR).")

    std_val = float(np.std(gray))
    if std_val < 2.0:
        raise FiberVisionError(
            "الصورة متجانسة أو فارغة تقريباً (تباين منخفض جداً). لا يمكن اكتشاف ألياف."
        )

    # تطبيق CLAHE عند الحاجة لتحسين الإضاءة غير المتجانسة
    clahe_applied = std_val < 58.0
    if clahe_applied:
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
    else:
        enhanced = gray

    # إزالة الضوضاء مع الحفاظ على بنية الألياف
    denoised = cv2.GaussianBlur(enhanced, (5, 5), 0)

    # Otsu Thresholding
    _, binary = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binary = _ensure_fibers_foreground(binary)

    # عمليات مورفولوجية لتنظيف الضوضاء الدقيقة وسد الفجوات البسيطة
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_open, iterations=1)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel_close, iterations=1)

    fg_ratio = float(np.count_nonzero(cleaned)) / float(cleaned.size)
    if fg_ratio < 0.001:
        raise FiberVisionError(
            "لم يُكتشف محتوى ألياف كافٍ بعد المعالجة. تحقق من الإضاءة والتركيز وتباين العينة."
        )
    if fg_ratio > 0.75:
        raise FiberVisionError(
            "نسبة المقدمة مرتفعة جداً بعد العتبة مما يشير إلى إضاءة أو خلفية غير مناسبة."
        )

    dist_transform = cv2.distanceTransform(cleaned, cv2.DIST_L2, 5)
    skeleton = _compute_skeleton(cleaned)

    return {
        "gray": gray,
        "enhanced": enhanced,
        "binary": cleaned,
        "distance_map": dist_transform,
        "skeleton": skeleton,
        "clahe_applied": clahe_applied,
        "contrast_std": round(std_val, 3),
        "foreground_ratio": round(fg_ratio, 5),
    }


def _estimate_component_length(skel_mask: np.ndarray) -> float:
    """
    تقدير طول الهيكل العظمي للمكوّن مع وزن الخطوات القطرية (sqrt(2)) والأفقية/العمودية (1).
    ملاحظة: يظل هذا تقديراً هندسياً رقمياً وليس طولاً فيزيائياً مطابقاً دائماً.
    """
    ys, xs = np.where(skel_mask > 0)
    count = len(xs)
    if count <= 1:
        return float(count)

    # نحسب عدد الجيران المباشرين (4-connected) والقطريين (8-connected minus 4)
    padded = np.pad((skel_mask > 0).astype(np.uint8), 1, mode="constant", constant_values=0)
    hv = (
        padded[:-2, 1:-1] + padded[2:, 1:-1] + padded[1:-1, :-2] + padded[1:-1, 2:]
    )
    diag = (
        padded[:-2, :-2] + padded[:-2, 2:] + padded[2:, :-2] + padded[2:, 2:]
    )
    active = skel_mask > 0
    hv_edges = float(np.sum(hv[active])) / 2.0
    diag_edges = float(np.sum(diag[active])) / 2.0
    estimated = hv_edges * 1.0 + diag_edges * math.sqrt(2.0)
    return float(max(estimated, float(count)))


def _estimate_orientation_deg(xs: np.ndarray, ys: np.ndarray) -> float:
    """تقدير زاوية الليفة بالدرجات ضمن المجال [0, 180) باستخدام PCA."""
    if len(xs) < 2:
        return 0.0
    pts = np.vstack([xs.astype(np.float64), ys.astype(np.float64)])
    pts -= np.mean(pts, axis=1, keepdims=True)
    cov = np.cov(pts)
    if cov.shape != (2, 2) or not np.all(np.isfinite(cov)):
        return 0.0
    eigvals, eigvecs = np.linalg.eigh(cov)
    principal = eigvecs[:, np.argmax(eigvals)]
    angle = math.degrees(math.atan2(float(principal[1]), float(principal[0]))) % 180.0
    return float(angle)


def _draw_overlay(base_bgr: np.ndarray, fibers: list[dict[str, Any]], skeleton: np.ndarray) -> np.ndarray:
    """رسم الألياف والهيكل العظمي ومراكزها على صورة توضيحية."""
    overlay = base_bgr.copy()
    # إبراز الهيكل العظمي باللون السيان الفاتح
    overlay[skeleton > 0] = (240, 210, 40)
    for f in fibers:
        cx, cy = int(round(f["center"][0])), int(round(f["center"][1]))
        cv2.circle(overlay, (cx, cy), 3, (40, 80, 255), -1)
    return overlay


def extract_fibers_data(
    image_path: str | Path | bytes | Any,
    um_per_pixel: float | None = None,
    min_length_px: float = MIN_FIBER_LENGTH_PX,
    min_area_px: int = MIN_FIBER_AREA_PX,
) -> dict[str, Any]:
    """
    الدالة الرئيسية لاستخراج بيانات الألياف المجهرية من الصورة.

    البنية الموحدة للناتج:
    {
        "fibers": [
            {"length": float, "width": float, "angle": float, "center": [x, y], ...}
        ],
        "skeleton_image": np.ndarray,
        "binary_image": np.ndarray,
        "overlay_image": np.ndarray,
        "stats": {
            "mean_length": float,
            "mean_width": float,
            "std_length": float,
            "std_width": float,
            "min_length": float,
            "max_length": float,
            "mean_angle": float,
            "count": int,
            "unit": "pixels" | "micrometers",
            ...
        },
        "image_shape": [height, width],
        "calibration": {"um_per_pixel": float | None, "unit": str},
        "warnings": list[str],
    }
    """
    if um_per_pixel is not None and um_per_pixel <= 0:
        raise FiberVisionError("قيمة المعايرة (um_per_pixel) يجب أن تكون أكبر من الصفر.")

    scale = float(um_per_pixel) if um_per_pixel is not None else 1.0
    unit = "micrometers" if um_per_pixel is not None else "pixels"

    bgr = load_image(image_path)
    prep = preprocess_image(bgr)

    binary = prep["binary"]
    skeleton = prep["skeleton"]
    dist_map = prep["distance_map"]
    assert isinstance(binary, np.ndarray)
    assert isinstance(skeleton, np.ndarray)
    assert isinstance(dist_map, np.ndarray)

    num_labels, labels, stats_cc, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

    fibers: list[dict[str, Any]] = []
    warnings: list[str] = []

    for label_id in range(1, num_labels):
        area = int(stats_cc[label_id, cv2.CC_STAT_AREA])
        if area < min_area_px:
            continue

        comp_mask = labels == label_id
        skel_comp = (skeleton > 0) & comp_mask
        skel_ys, skel_xs = np.where(skel_comp)

        if len(skel_xs) == 0:
            ys, xs = np.where(comp_mask)
            length_px = float(max(stats_cc[label_id, cv2.CC_STAT_WIDTH], stats_cc[label_id, cv2.CC_STAT_HEIGHT]))
            width_px = float(2.0 * np.median(dist_map[comp_mask]))
            angle = _estimate_orientation_deg(xs, ys)
            cx = float(np.mean(xs))
            cy = float(np.mean(ys))
        else:
            # نستخدم فقط جزء الهيكل العظمي للمكوّن
            x0 = int(stats_cc[label_id, cv2.CC_STAT_LEFT])
            y0 = int(stats_cc[label_id, cv2.CC_STAT_TOP])
            bw = int(stats_cc[label_id, cv2.CC_STAT_WIDTH])
            bh = int(stats_cc[label_id, cv2.CC_STAT_HEIGHT])
            sub_skel = skel_comp[y0:y0 + bh, x0:x0 + bw].astype(np.uint8)
            length_px = _estimate_component_length(sub_skel)
            widths = dist_map[skel_comp] * 2.0
            width_px = float(np.median(widths)) if widths.size > 0 else 1.0
            angle = _estimate_orientation_deg(skel_xs, skel_ys)
            cx = float(np.mean(skel_xs))
            cy = float(np.mean(skel_ys))

        if length_px < min_length_px:
            continue

        aspect_ratio = float(length_px / max(width_px, 1e-3))
        fibers.append(
            {
                "length": round(length_px * scale, 3),
                "width": round(max(width_px, 0.5) * scale, 3),
                "angle": round(angle, 2),
                "center": [round(cx * scale, 2), round(cy * scale, 2)],
                "area_px": area,
                "aspect_ratio": round(aspect_ratio, 3),
            }
        )

    if len(fibers) < MIN_FIBERS_REQUIRED:
        raise FiberVisionError(
            f"عدد الألياف المكتشفة قليل جداً ({len(fibers)}). "
            f"الحد الأدنى المطلوب للتحليل الموثوق مبدئياً هو {MIN_FIBERS_REQUIRED} ألياف."
        )

    lengths = np.array([f["length"] for f in fibers], dtype=np.float64)
    widths = np.array([f["width"] for f in fibers], dtype=np.float64)
    angles = np.array([f["angle"] for f in fibers], dtype=np.float64)

    # متوسط دائري للزوايا في المجال [0, 180)
    rad2 = np.deg2rad(angles * 2.0)
    mean_angle = (math.degrees(math.atan2(float(np.mean(np.sin(rad2))), float(np.mean(np.cos(rad2))))) / 2.0) % 180.0

    # تحذيرات علمية صادقة
    if um_per_pixel is None:
        warnings.append("القيم مقاسة بوحدة البكسل (pixels) لعدم إدخال معايرة المجهر.")
    if any(f["area_px"] > 1200 for f in fibers):
        warnings.append("وُجدت مكونات كبيرة قد تمثل أليافاً متشابكة أو متقاطعة كعنصر واحد.")
    warnings.append("طول Skeleton يمثل تقديراً رقمياً ولا يطابق دائماً الطول الفيزيائي الحقيقي.")

    overlay_bgr = _draw_overlay(bgr, fibers, skeleton)
    h, w = bgr.shape[:2]

    return {
        "fibers": fibers,
        "skeleton_image": skeleton,
        "binary_image": binary,
        "overlay_image": overlay_bgr,
        "stats": {
            "count": int(len(fibers)),
            "mean_length": round(float(np.mean(lengths)), 3),
            "std_length": round(float(np.std(lengths)), 3),
            "min_length": round(float(np.min(lengths)), 3),
            "max_length": round(float(np.max(lengths)), 3),
            "mean_width": round(float(np.mean(widths)), 3),
            "std_width": round(float(np.std(widths)), 3),
            "mean_angle": round(float(mean_angle), 2),
            "unit": unit,
            "clahe_applied": bool(prep["clahe_applied"]),
            "contrast_std": float(prep["contrast_std"]),
            "foreground_ratio": float(prep["foreground_ratio"]),
            "skeleton_backend": "skimage" if HAS_SKIMAGE else "zhang-suen-numpy",
        },
        "image_shape": [int(h), int(w)],
        "calibration": {
            "um_per_pixel": um_per_pixel,
            "unit": unit,
        },
        "warnings": warnings,
    }
