"""
وحدة طبقة الذكاء الاصطناعي القابلة للتوسع (AI Adapter) في Q-PaperKey.

مبدأ الصدق العلمي:
- المنفّذ فعلياً حالياً هو: الرؤية الحاسوبية التقليدية (Traditional CV) عبر fiber_vision.py
  مع مقارنة توزيعات هندسية وإحصائية عبر crypto_engine.py.
- لا يتضمن هذا الملف أي نموذج مدرّب وهمي أو أرقام دقة مختلقة.
- يوفر واجهات برمجية نظيفة لدمج نماذج ML (scikit-learn) أو Deep Learning (U-Net / Mask R-CNN)
  عند توفر بيانات مجهرية حقيقية موسومة وكافية للتدريب والاختبار.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

try:
    import sklearn  # type: ignore
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


@dataclass
class AICapabilityStatus:
    """حالة تنفيذ كل طبقة في مسار التحليل."""

    traditional_cv: str = "منفذ فعلياً (OpenCV + NumPy + Zhang-Suen / skimage)"
    statistical_ml: str = (
        "جاهز للدمج (يتطلب بيانات موسومة حقيقية للتدريب والاختبار)"
        if HAS_SKLEARN
        else "جاهز كمعمارية (يتطلب تثبيت scikit-learn + بيانات موسومة حقيقية)"
    )
    deep_learning: str = "مستقبلي (معمارية مقترحة لـ U-Net / Mask R-CNN عند توفر بيانات كافية)"


def get_ai_status() -> dict[str, str]:
    """إرجاع وصف واضح وصادق لما هو منفّذ فعلياً وما هو تجريبي أو مستقبلي."""
    status = AICapabilityStatus()
    return {
        "traditional_cv": status.traditional_cv,
        "statistical_ml": status.statistical_ml,
        "deep_learning": status.deep_learning,
        "active_model": "لا يوجد نموذج ML/DL مدرّب مفعّل حالياً (يعمل النظام بالرؤية الحاسوبية التقليدية).",
    }


def extract_pair_feature_vector(fp_a: dict[str, Any], fp_b: dict[str, Any]) -> np.ndarray:
    """
    تحويل بصمتين هندسيتين إلى متجه فروقات رقمي جاهز لتغذية مصنّف ثنائي (مطابق/غير مطابق)
    عند توفر مجموعة بيانات موسومة حقيقية.
    """
    fa = fp_a.get("features", {})
    fb = fp_b.get("features", {})
    keys_vec = [
        "length_rel_quantiles",
        "width_rel_quantiles",
        "aspect_rel_quantiles",
        "angle_hist_aligned",
        "pairwise_angle_hist",
        "pairwise_dist_quantiles",
    ]
    diffs: list[float] = []
    for k in keys_vec:
        va = np.array(fa.get(k, []), dtype=np.float64)
        vb = np.array(fb.get(k, []), dtype=np.float64)
        if va.size > 0 and va.size == vb.size:
            diffs.extend(np.abs(va - vb).tolist())

    for k in ("orientation_resultant", "orientation_entropy", "length_cv", "width_cv", "log_fiber_count"):
        diffs.append(abs(float(fa.get(k, 0.0)) - float(fb.get(k, 0.0))))

    return np.array(diffs, dtype=np.float64)


class FiberPairMLVerifier:
    """
    واجهة قابلة للتدريب لمقارنة بصمات الألياف بالتعلم الآلي (مثل RandomForest / LogisticRegression).
    لن يُدرَّب هذا الكائن إلا على بيانات حقيقية موسومة يقدّمها المستخدم أو الباحث.
    """

    def __init__(self) -> None:
        self.model: Any = None
        self.is_trained: bool = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        if not HAS_SKLEARN:
            raise RuntimeError("مكتبة scikit-learn غير مثبتة في هذه البيئة.")
        if X.shape[0] < 20 or len(np.unique(y)) < 2:
            raise ValueError(
                "البيانات غير كافية للتدريب الموثوق (مطلوب 20 عينة موسومة على الأقل وفئتان)."
            )
        from sklearn.linear_model import LogisticRegression  # type: ignore

        clf = LogisticRegression(max_iter=1000)
        clf.fit(X, y)
        self.model = clf
        self.is_trained = True

    def predict_match_probability(self, fp_a: dict[str, Any], fp_b: dict[str, Any]) -> float | None:
        if not self.is_trained or self.model is None:
            return None
        vec = extract_pair_feature_vector(fp_a, fp_b).reshape(1, -1)
        probs = self.model.predict_proba(vec)
        return float(probs[0, 1])
