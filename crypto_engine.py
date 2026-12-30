"""
وحدة البصمة الهندسية-الإحصائية والتشفير والشهادات الرقمية (Crypto Engine) — دور يوسف.

تتضمن:
- بناء بصمة هندسية وإحصائية قابلة للمقارنة من توزيعات جميع الألياف المكتشفة
  (دون الادعاء بأنها "طوبولوجية" بالمعنى الرياضي الدقيق).
- توليد مفاتيح ECDSA (منحنى SECP256R1 / P-256) وحفظها بأمان في keys/ أو قراءتها من متغيرات البيئة.
- إصدار شهادات رقمية بصيغة Canonical JSON وتوقيعها باستخدام ECDSA-SHA256.
- توليد وقراءة QR Code (بدون المفتاح الخاص مطلقاً).
- التحقق المنظّم مع فصل تام بين:
  1) صحة التوقيع الرقمي بالمفتاح العام الموثوق.
  2) مطابقة البصمة الفيزيائية للورقة (متطابقة / غير حاسمة / غير متطابقة).
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

from config.settings import (
    DEFAULT_ISSUER,
    ENV_PRIVATE_KEY_PEM,
    ENV_PUBLIC_KEY_PEM,
    FINGERPRINT_ALGO_VERSION,
    KEYS_DIR,
    PRIVATE_KEY_PATH,
    PUBLIC_KEY_PATH,
    SIGNATURE_ALGORITHM,
    SIMILARITY_INCONCLUSIVE_LOW,
    SIMILARITY_MATCH_THRESHOLD,
    SYSTEM_VERSION,
    VERIFY_BASE_URL,
)
from utils.helpers import utc_now_iso
from utils.qr_codec import decode_qr_from_image, generate_qr_bytes, generate_qr_image, save_qr_code
from utils.validators import validate_certificate_info, validate_certificate_structure


class CryptoEngineError(ValueError):
    """خطأ واضح عند فشل عمليات التشفير أو التوقيع أو بناء البصمة."""


def canonical_json_bytes(data: dict[str, Any]) -> bytes:
    """تحويل القاموس إلى تمثيل Canonical JSON ثابت وقابل للتحقق التشفيري."""
    text = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return text.encode("utf-8")


def _quantiles(arr: np.ndarray, qs: list[float]) -> list[float]:
    if arr.size == 0:
        return [0.0 for _ in qs]
    return [round(float(v), 5) for v in np.quantile(arr, qs)]


def _rotation_aligned_angle_hist(angles_deg: np.ndarray, bins: int = 12) -> list[float]:
    """
    مخطط تكراري نسبي للزوايا في المجال [0, 180) مستقر أمام الدوران:
    يُزاح بالنسبة للزاوية السائدة (الذروة الدائرية) ويُطبّع ليصبح مجموعه 1.0.
    """
    if angles_deg.size == 0:
        return [0.0] * bins
    hist, _ = np.histogram(angles_deg % 180.0, bins=bins, range=(0.0, 180.0))
    hist = hist.astype(np.float64)
    total = float(np.sum(hist))
    if total <= 0:
        return [0.0] * bins
    hist /= total
    peak_idx = int(np.argmax(hist))
    aligned = np.roll(hist, -peak_idx)
    return [round(float(x), 5) for x in aligned]


def _pairwise_distance_stats(centers: np.ndarray, norm_scale: float) -> list[float]:
    """توزيع المسافات النسبية بين مراكز الألياف (مستقر أمام الإزاحة والتكبير)."""
    n = centers.shape[0]
    if n < 2 or norm_scale <= 1e-6:
        return [0.0, 0.0, 0.0, 0.0, 0.0]

    # لتسريع الحساب في العينات الكبيرة نأخذ حتى 80 ليفة موزعة بالتساوي
    if n > 80:
        idx = np.linspace(0, n - 1, 80, dtype=int)
        pts = centers[idx]
    else:
        pts = centers

    diff = pts[:, None, :] - pts[None, :, :]
    dists = np.sqrt(np.sum(diff ** 2, axis=2))
    tri = dists[np.triu_indices(pts.shape[0], k=1)] / norm_scale
    return _quantiles(tri, [0.1, 0.25, 0.5, 0.75, 0.9])


def _pairwise_angle_diff_hist(angles_deg: np.ndarray, bins: int = 9) -> list[float]:
    """
    توزيع الفروقات الزاوية المطلقة بين أزواج الألياف ضمن [0, 90]:
    مقاوم تماماً لدوران الورقة بالكامل تحت المجهر.
    """
    n = angles_deg.size
    if n < 2:
        return [0.0] * bins
    if n > 80:
        idx = np.linspace(0, n - 1, 80, dtype=int)
        ang = angles_deg[idx] % 180.0
    else:
        ang = angles_deg % 180.0

    diff = np.abs(ang[:, None] - ang[None, :])
    diff = np.minimum(diff, 180.0 - diff)
    tri = diff[np.triu_indices(ang.size, k=1)]
    hist, _ = np.histogram(tri, bins=bins, range=(0.0, 90.0))
    hist = hist.astype(np.float64)
    s = float(np.sum(hist))
    if s > 0:
        hist /= s
    return [round(float(v), 5) for v in hist]


def build_geometric_fingerprint(
    fibers_list: list[dict[str, Any]],
    image_shape: list[int] | tuple[int, int] | None = None,
) -> dict[str, Any]:
    """
    بناء بصمة هندسية وإحصائية شاملة اعتماداً على جميع الألياف المكتشفة:
    - توزيعات الأطوال النسبية (مطبّعة بالوسيط لتخفيف أثر التكبير)
    - توزيعات العروض النسبية ونسبة الطول إلى العرض (Aspect Ratio)
    - توزيع الزوايا المُحاذاة وتوزيع الفروقات الزاوية الزوجية (مقاوم للدوران)
    - مقياس اللاتماثل الاتجاهي (Orientation Resultant Length) والإنتروبيا الاتجاهية
    - توزيع المسافات النسبية بين مراكز الألياف
    - هاش SHA-256 للمتجه الكمي الموحّد
    """
    if not isinstance(fibers_list, list) or len(fibers_list) < 2:
        raise CryptoEngineError("يلزم توفير قائمتين على الأقل من خصائص الألياف لبناء بصمة قابلة للمقارنة.")

    lengths = np.array([float(f["length"]) for f in fibers_list], dtype=np.float64)
    widths = np.array([float(f["width"]) for f in fibers_list], dtype=np.float64)
    angles = np.array([float(f["angle"]) % 180.0 for f in fibers_list], dtype=np.float64)
    centers = np.array([f["center"][:2] for f in fibers_list], dtype=np.float64)

    if not (np.all(np.isfinite(lengths)) and np.all(np.isfinite(widths)) and np.all(np.isfinite(angles))):
        raise CryptoEngineError("بيانات الألياف تحتوي قيماً غير صالحة (NaN أو Infinity).")

    med_len = max(float(np.median(lengths)), 1e-6)
    med_wid = max(float(np.median(widths)), 1e-6)
    rel_lengths = lengths / med_len
    rel_widths = widths / med_wid
    aspect_ratios = lengths / np.maximum(widths, 1e-3)
    rel_aspects = aspect_ratios / max(float(np.median(aspect_ratios)), 1e-6)

    # تطبيع مراكز الألياف
    center_spread = float(np.sqrt(np.mean(np.sum((centers - np.mean(centers, axis=0)) ** 2, axis=1))))
    if image_shape and len(image_shape) == 2 and image_shape[0] > 0 and image_shape[1] > 0:
        diag = math.hypot(float(image_shape[0]), float(image_shape[1]))
        norm_scale = max(diag, 1e-6)
    else:
        norm_scale = max(center_spread * 2.5, 1e-6)

    length_qs = _quantiles(rel_lengths, [0.1, 0.25, 0.5, 0.75, 0.9])
    width_qs = _quantiles(rel_widths, [0.1, 0.25, 0.5, 0.75, 0.9])
    aspect_qs = _quantiles(rel_aspects, [0.1, 0.25, 0.5, 0.75, 0.9])
    angle_hist = _rotation_aligned_angle_hist(angles, bins=12)
    pair_angle_hist = _pairwise_angle_diff_hist(angles, bins=9)
    pair_dist_qs = _pairwise_distance_stats(centers, norm_scale)

    # مقياس التركيز الاتجاهي (Resultant length R في المجال [0, 1])
    rad2 = np.deg2rad(angles * 2.0)
    r_val = float(math.hypot(float(np.mean(np.cos(rad2))), float(np.mean(np.sin(rad2)))))

    # إنتروبيا توزيع الزوايا المطبّعة [0, 1]
    ah = np.array(angle_hist, dtype=np.float64)
    ah_nz = ah[ah > 0]
    orient_entropy = float(-np.sum(ah_nz * np.log2(ah_nz)) / math.log2(len(angle_hist))) if ah_nz.size > 0 else 0.0

    # نسب شكلية عامة مقاومة للتكبير
    length_cv = float(np.std(lengths) / max(float(np.mean(lengths)), 1e-6))
    width_cv = float(np.std(widths) / max(float(np.mean(widths)), 1e-6))
    mean_aspect = float(np.mean(aspect_ratios))
    log_count = float(math.log1p(len(fibers_list)))

    # بناء المتجه الرقمي الكمي
    vector_components = {
        "length_rel_quantiles": length_qs,
        "width_rel_quantiles": width_qs,
        "aspect_rel_quantiles": aspect_qs,
        "angle_hist_aligned": angle_hist,
        "pairwise_angle_hist": pair_angle_hist,
        "pairwise_dist_quantiles": pair_dist_qs,
        "orientation_resultant": round(r_val, 5),
        "orientation_entropy": round(orient_entropy, 5),
        "length_cv": round(length_cv, 5),
        "width_cv": round(width_cv, 5),
        "mean_aspect_ratio": round(mean_aspect, 4),
        "fiber_count": int(len(fibers_list)),
        "log_fiber_count": round(log_count, 5),
    }

    digest = hashlib.sha256(canonical_json_bytes(vector_components)).hexdigest()

    return {
        "type": "geometric_statistical_fingerprint",
        "algorithm_version": FINGERPRINT_ALGO_VERSION,
        "fiber_count": int(len(fibers_list)),
        "features": vector_components,
        "digest_sha256": digest,
        "note": "بصمة هندسية وإحصائية مشتقة من توزيعات جميع الألياف المكتشفة (ليست طوبولوجية بالمعنى الرياضي الصارم).",
    }


def build_topological_fingerprint(
    fibers_list: list[dict[str, Any]],
    image_shape: list[int] | tuple[int, int] | None = None,
) -> dict[str, Any]:
    """
    دالة توافقية تحيل مباشرة إلى build_geometric_fingerprint.
    تستخدم اسم العقد المطلوب مع توضيح صريح أن التمثيل هندسي وإحصائي وليس طوبولوجياً صارماً.
    """
    return build_geometric_fingerprint(fibers_list, image_shape=image_shape)


def generate_keys(
    keys_dir: str | Path = KEYS_DIR,
    overwrite: bool = False,
) -> tuple[Path, Path]:
    """
    توليد زوج مفاتيح ECDSA (SECP256R1 / P-256) وحفظهما بصيغة PEM.
    ملاحظة أمنية: يجب عدم رفع private_key.pem إلى المستودع العام أبداً.
    """
    target_dir = Path(keys_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    priv_path = target_dir / "private_key.pem"
    pub_path = target_dir / "public_key.pem"

    if priv_path.exists() and pub_path.exists() and not overwrite:
        return priv_path, pub_path

    private_key = ec.generate_private_key(ec.SECP256R1())
    public_key = private_key.public_key()

    priv_pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    pub_pem = public_key.public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )

    priv_path.write_bytes(priv_pem)
    try:
        os.chmod(priv_path, 0o600)
    except OSError:
        pass
    pub_path.write_bytes(pub_pem)
    return priv_path, pub_path


def load_private_key(private_key_path: str | Path | None = None) -> ec.EllipticCurvePrivateKey:
    """تحميل المفتاح الخاص من متغير البيئة أو من الملف المحلي."""
    env_pem = os.getenv(ENV_PRIVATE_KEY_PEM, "").strip()
    if env_pem and private_key_path is None:
        pem_bytes = env_pem.replace("\\n", "\n").encode("utf-8")
        key = serialization.load_pem_private_key(pem_bytes, password=None)
        if not isinstance(key, ec.EllipticCurvePrivateKey):
            raise CryptoEngineError("المفتاح الخاص في متغير البيئة ليس مفتاح ECDSA صالحاً.")
        return key

    path = Path(private_key_path) if private_key_path is not None else PRIVATE_KEY_PATH
    if not path.exists():
        raise CryptoEngineError(
            "المفتاح الخاص غير موجود. أنشئ المفاتيح أولاً أو اضبط متغير البيئة QPAPERKEY_PRIVATE_KEY_PEM."
        )
    key = serialization.load_pem_private_key(path.read_bytes(), password=None)
    if not isinstance(key, ec.EllipticCurvePrivateKey):
        raise CryptoEngineError("ملف المفتاح الخاص لا يحتوي مفتاح ECDSA صالحاً.")
    return key


def load_public_key(public_key_path: str | Path | None = None) -> ec.EllipticCurvePublicKey:
    """تحميل المفتاح العام الموثوق من متغير البيئة أو من الملف المحلي."""
    env_pem = os.getenv(ENV_PUBLIC_KEY_PEM, "").strip()
    if env_pem and public_key_path is None:
        pem_bytes = env_pem.replace("\\n", "\n").encode("utf-8")
        key = serialization.load_pem_public_key(pem_bytes)
        if not isinstance(key, ec.EllipticCurvePublicKey):
            raise CryptoEngineError("المفتاح العام في متغير البيئة ليس مفتاح ECDSA صالحاً.")
        return key

    path = Path(public_key_path) if public_key_path is not None else PUBLIC_KEY_PATH
    if not path.exists():
        raise CryptoEngineError(
            "المفتاح العام غير موجود. أنشئ المفاتيح أولاً أو اضبط متغير البيئة QPAPERKEY_PUBLIC_KEY_PEM."
        )
    key = serialization.load_pem_public_key(path.read_bytes())
    if not isinstance(key, ec.EllipticCurvePublicKey):
        raise CryptoEngineError("ملف المفتاح العام لا يحتوي مفتاح ECDSA صالحاً.")
    return key


def issue_certificate(
    cert_info: dict[str, Any],
    fingerprint: dict[str, Any],
    private_key_path: str | Path | None = None,
    mode: str = "REAL",
) -> dict[str, Any]:
    """
    إنشاء شهادة موقعة رقمياً بصيغة Canonical JSON مع ECDSA-SHA256.
    """
    clean_info = validate_certificate_info(cert_info)
    if not isinstance(fingerprint, dict) or "features" not in fingerprint:
        raise CryptoEngineError("البصمة الممررة لإصدار الشهادة غير صالحة.")

    cert_id = cert_info.get("certificate_id") or f"QPK-{uuid.uuid4().hex[:12].upper()}"
    payload: dict[str, Any] = {
        "certificate_id": str(cert_id),
        "document_name": clean_info["document_name"],
        "document_type": clean_info["document_type"],
        "serial_number": clean_info["serial_number"],
        "issuer": clean_info["issuer"] or DEFAULT_ISSUER,
        "notes": clean_info["notes"],
        "issued_at": utc_now_iso(),
        "mode": mode,
        "algorithm_version": fingerprint.get("algorithm_version", FINGERPRINT_ALGO_VERSION),
        "signature_algorithm": SIGNATURE_ALGORITHM,
        "system_version": SYSTEM_VERSION,
        "fingerprint": fingerprint,
    }

    private_key = load_private_key(private_key_path)
    msg_bytes = canonical_json_bytes(payload)
    sig_bytes = private_key.sign(msg_bytes, ec.ECDSA(hashes.SHA256()))
    sig_b64 = base64.b64encode(sig_bytes).decode("ascii")

    return {
        "payload": payload,
        "signature": sig_b64,
        "signature_algorithm": SIGNATURE_ALGORITHM,
    }


def build_qr_payload(cert_doc: dict[str, Any]) -> str:
    """
    إنشاء حمولة نصية مختصرة لرمز QR Code لا تحتوي أي مفتاح خاص أبداً.
    تستخدم رابط تحقق إن عُرّف QPAPERKEY_VERIFY_BASE_URL أو JSON مصغراً للمعرّف.
    """
    payload = cert_doc["payload"]
    cert_id = str(payload["certificate_id"])
    digest_prefix = str(payload["fingerprint"].get("digest_sha256", ""))[:16]
    if VERIFY_BASE_URL:
        sep = "&" if "?" in VERIFY_BASE_URL else "?"
        return f"{VERIFY_BASE_URL}{sep}cert={cert_id}&h={digest_prefix}"
    compact = {
        "v": 1,
        "id": cert_id,
        "h": digest_prefix,
    }
    return json.dumps(compact, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def parse_qr_payload(qr_data: str | dict[str, Any]) -> dict[str, Any]:
    """تحليل حمولة QR سواء كانت JSON شهادة كاملة أو حمولة معرّف مختصرة أو رابط."""
    if isinstance(qr_data, dict):
        return qr_data
    text = str(qr_data).strip()
    if not text:
        raise CryptoEngineError("بيانات QR فارغة.")

    if text.startswith("{"):
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError as exc:
            raise CryptoEngineError(f"تعذّر تحليل بيانات QR كـ JSON: {exc}") from exc

    if "cert=" in text:
        from urllib.parse import parse_qs, urlparse
        qs = parse_qs(urlparse(text).query)
        cid = qs.get("cert", [""])[0]
        h = qs.get("h", [""])[0]
        if cid:
            return {"v": 1, "id": cid, "h": h}

    return {"v": 1, "id": text, "h": ""}


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.clip(np.dot(a, b) / (na * nb), 0.0, 1.0))


def _l1_sim(a: np.ndarray, b: np.ndarray, scale: float = 1.0) -> float:
    if a.size == 0 or b.size == 0 or a.size != b.size:
        return 0.0
    dist = float(np.mean(np.abs(a - b)))
    return float(math.exp(-dist / max(scale, 1e-6)))


def compare_fingerprints(
    fp_registered: dict[str, Any],
    fp_live: dict[str, Any],
) -> dict[str, Any]:
    """
    حساب درجة التشابه بين البصمة المسجلة والبصمة المستخرجة حديثاً عبر مكونات مرجّحة:
    - توزيعات الأطوال والعروض ونسبة الطول/العرض
    - توزيع الزوايا المُحاذاة والفروقات الزاوية الزوجية
    - توزيع المسافات النسبية بين المراكز
    - الخصائص الإجمالية (التركيز الاتجاهي، الإنتروبيا، عدد الألياف اللوغاريتمي)
    """
    f1 = fp_registered.get("features", {})
    f2 = fp_live.get("features", {})
    if not f1 or not f2:
        raise CryptoEngineError("إحدى البصمتين لا تحتوي حقل features صالح.")

    s_len = _l1_sim(np.array(f1["length_rel_quantiles"]), np.array(f2["length_rel_quantiles"]), scale=0.65)
    s_wid = _l1_sim(np.array(f1["width_rel_quantiles"]), np.array(f2["width_rel_quantiles"]), scale=0.55)
    s_asp = _l1_sim(np.array(f1["aspect_rel_quantiles"]), np.array(f2["aspect_rel_quantiles"]), scale=0.70)
    s_ang = _cosine_sim(np.array(f1["angle_hist_aligned"]), np.array(f2["angle_hist_aligned"]))
    s_pang = _cosine_sim(np.array(f1["pairwise_angle_hist"]), np.array(f2["pairwise_angle_hist"]))
    s_dist = _l1_sim(np.array(f1["pairwise_dist_quantiles"]), np.array(f2["pairwise_dist_quantiles"]), scale=0.25)

    scalar1 = np.array([
        float(f1.get("orientation_resultant", 0.0)),
        float(f1.get("orientation_entropy", 0.0)),
        float(f1.get("length_cv", 0.0)),
        float(f1.get("width_cv", 0.0)),
    ])
    scalar2 = np.array([
        float(f2.get("orientation_resultant", 0.0)),
        float(f2.get("orientation_entropy", 0.0)),
        float(f2.get("length_cv", 0.0)),
        float(f2.get("width_cv", 0.0)),
    ])
    s_scalar = _l1_sim(scalar1, scalar2, scale=0.35)

    c1 = float(f1.get("log_fiber_count", math.log1p(fp_registered.get("fiber_count", 0))))
    c2 = float(f2.get("log_fiber_count", math.log1p(fp_live.get("fiber_count", 0))))
    s_count = math.exp(-abs(c1 - c2) / 1.1)

    weights = {
        "length": 0.16,
        "width": 0.12,
        "aspect": 0.10,
        "angle_hist": 0.15,
        "pairwise_angle": 0.17,
        "pairwise_dist": 0.12,
        "global_stats": 0.10,
        "count_density": 0.08,
    }
    components = {
        "length": round(s_len, 4),
        "width": round(s_wid, 4),
        "aspect": round(s_asp, 4),
        "angle_hist": round(s_ang, 4),
        "pairwise_angle": round(s_pang, 4),
        "pairwise_dist": round(s_dist, 4),
        "global_stats": round(s_scalar, 4),
        "count_density": round(s_count, 4),
    }

    overall = sum(components[k] * weights[k] for k in weights)
    return {
        "similarity_score": round(float(np.clip(overall, 0.0, 1.0)), 4),
        "components": components,
        "weights": weights,
    }


def verify_signature(
    cert_doc: dict[str, Any],
    public_key_path: str | Path | None = None,
) -> tuple[bool, str]:
    """التحقق التشفيري من توقيع الشهادة باستخدام المفتاح العام الموثوق."""
    ok_struct, struct_msg = validate_certificate_structure(cert_doc)
    if not ok_struct:
        return False, struct_msg

    try:
        public_key = load_public_key(public_key_path)
    except CryptoEngineError as exc:
        return False, str(exc)

    try:
        sig_bytes = base64.b64decode(cert_doc["signature"].encode("ascii"), validate=True)
    except Exception:
        return False, "فشل فك ترميز التوقيع الرقمي (Base64 غير صالح)."

    msg_bytes = canonical_json_bytes(cert_doc["payload"])
    try:
        public_key.verify(sig_bytes, msg_bytes, ec.ECDSA(hashes.SHA256()))
        return True, "التوقيع الرقمي صحيح ومطابق للمفتاح العام الموثوق."
    except InvalidSignature:
        return False, "التوقيع الرقمي غير صحيح: ربما عُدّلت البيانات أو استُخدم مفتاح غير موثوق."


def verify_certificate(
    qr_data: dict[str, Any] | str,
    live_fingerprint: dict[str, Any] | None,
    public_key_path: str | Path | None = None,
    match_threshold: float = SIMILARITY_MATCH_THRESHOLD,
    inconclusive_low: float = SIMILARITY_INCONCLUSIVE_LOW,
    expected_cert_id: str | None = None,
) -> dict[str, Any]:
    """
    التحقق الشامل من الشهادة والورقة مع فصل تام بين:
    - صحة التوقيع الرقمي
    - مطابقة البصمة الفيزيائية للورقة
    - القرار النهائي (مع دعم الحالات غير الحاسمة)
    """
    if isinstance(qr_data, str):
        try:
            cert_doc = json.loads(qr_data)
        except json.JSONDecodeError:
            return {
                "structure_valid": False,
                "signature_status": "invalid",
                "signature_valid": False,
                "signature_message": "تعذّر قراءة بيانات الشهادة كـ JSON صالح.",
                "fingerprint_status": "unavailable",
                "similarity_score": None,
                "component_scores": {},
                "thresholds": {"match": match_threshold, "inconclusive_low": inconclusive_low},
                "final_decision": "مرفوضة — بنية الشهادة غير صالحة",
                "final_code": "INVALID_STRUCTURE",
                "certificate_id": None,
                "disclaimer": "هذا النظام تجريبي ولا يثبت الأصالة بنسبة 100%.",
            }
    else:
        cert_doc = qr_data

    ok_struct, struct_msg = validate_certificate_structure(cert_doc)
    if not ok_struct:
        return {
            "structure_valid": False,
            "signature_status": "invalid",
            "signature_valid": False,
            "signature_message": struct_msg,
            "fingerprint_status": "unavailable",
            "similarity_score": None,
            "component_scores": {},
            "thresholds": {"match": match_threshold, "inconclusive_low": inconclusive_low},
            "final_decision": "مرفوضة — بنية الشهادة غير مكتملة",
            "final_code": "INVALID_STRUCTURE",
            "certificate_id": None,
            "disclaimer": "هذا النظام تجريبي ولا يثبت الأصالة بنسبة 100%.",
        }

    cert_id = str(cert_doc["payload"]["certificate_id"])
    if expected_cert_id and cert_id != expected_cert_id.strip():
        return {
            "structure_valid": True,
            "signature_status": "invalid",
            "signature_valid": False,
            "signature_message": "معرّف الشهادة لا يطابق المعرّف الموجود في رمز QR.",
            "fingerprint_status": "unavailable",
            "similarity_score": None,
            "component_scores": {},
            "thresholds": {"match": match_threshold, "inconclusive_low": inconclusive_low},
            "final_decision": "مرفوضة — تعارض بين QR والشهادة",
            "final_code": "QR_CERT_MISMATCH",
            "certificate_id": cert_id,
            "disclaimer": "هذا النظام تجريبي ولا يثبت الأصالة بنسبة 100%.",
        }

    sig_valid, sig_msg = verify_signature(cert_doc, public_key_path=public_key_path)
    sig_status = "valid" if sig_valid else "invalid"

    # حساب تشابه البصمة حتى لو فشل التوقيع (لفصل التشخيصين بوضوح)
    similarity_score: float | None = None
    component_scores: dict[str, float] = {}
    if live_fingerprint is None:
        fp_status = "unavailable"
        fp_msg = "لم تُقدّم بصمة حية للورقة لمقارنتها."
    else:
        try:
            cmp_res = compare_fingerprints(cert_doc["payload"]["fingerprint"], live_fingerprint)
            similarity_score = cmp_res["similarity_score"]
            component_scores = cmp_res["components"]
            if similarity_score >= match_threshold:
                fp_status = "matched"
                fp_msg = f"بصمة الورقة متطابقة بدرجة كافية تجريبياً ({similarity_score:.2%})."
            elif similarity_score >= inconclusive_low:
                fp_status = "inconclusive"
                fp_msg = f"النتيجة غير حاسمة ({similarity_score:.2%}) وتحتاج مراجعة بشرية أو إعادة تصوير بمعايرة أوضح."
            else:
                fp_status = "mismatched"
                fp_msg = f"بصمة الورقة غير متطابقة ({similarity_score:.2%})."
        except CryptoEngineError as exc:
            fp_status = "unavailable"
            fp_msg = str(exc)

    # القرار النهائي يجمع التشخيصين دون خلطهما
    if not sig_valid:
        final_code = "INVALID_SIGNATURE"
        final_decision = "تحذير أمني — التوقيع الرقمي غير صحيح (الشهادة مرفوضة بغض النظر عن تشابه البصمة)"
    elif fp_status == "matched":
        final_code = "VERIFIED_EXPERIMENTAL"
        final_decision = "توقيع رقمي صحيح + بصمة متطابقة بدرجة كافية (مؤشر إيجابي تجريبي، ليس إثباتاً مطلقاً 100%)"
    elif fp_status == "inconclusive":
        final_code = "INCONCLUSIVE"
        final_decision = "توقيع رقمي صحيح + بصمة غير حاسمة (تحتاج مراجعة أو إعادة تصوير)"
    elif fp_status == "mismatched":
        final_code = "PHYSICAL_MISMATCH"
        final_decision = "توقيع رقمي صحيح + بصمة غير متطابقة (احتمال نسخ QR أو اختلاف الورقة الفيزيائية)"
    else:
        final_code = "SIGNATURE_ONLY"
        final_decision = "توقيع رقمي صحيح فقط — لم يُفحص تطابق الورقة الفيزيائية"

    return {
        "structure_valid": True,
        "certificate_id": cert_id,
        "document_name": cert_doc["payload"].get("document_name", ""),
        "issuer": cert_doc["payload"].get("issuer", ""),
        "issued_at": cert_doc["payload"].get("issued_at", ""),
        "signature_status": sig_status,
        "signature_valid": sig_valid,
        "signature_message": sig_msg,
        "fingerprint_status": fp_status,
        "fingerprint_message": fp_msg,
        "similarity_score": similarity_score,
        "component_scores": component_scores,
        "thresholds": {
            "match": match_threshold,
            "inconclusive_low": inconclusive_low,
        },
        "final_decision": final_decision,
        "final_code": final_code,
        "disclaimer": (
            "تنبيه علمي: هذا نموذج بحثي تجريبي. صحة التوقيع الرقمي تثبت سلامة بيانات الشهادة فقط، "
            "أما QR فهو قابل للنسخ ولا يثبت أصالة الورقة وحده."
        ),
    }


__all__ = [
    "CryptoEngineError",
    "build_geometric_fingerprint",
    "build_topological_fingerprint",
    "canonical_json_bytes",
    "compare_fingerprints",
    "decode_qr_from_image",
    "generate_keys",
    "generate_qr_bytes",
    "generate_qr_image",
    "issue_certificate",
    "load_private_key",
    "load_public_key",
    "parse_qr_payload",
    "save_qr_code",
    "build_qr_payload",
    "verify_certificate",
    "verify_signature",
]
