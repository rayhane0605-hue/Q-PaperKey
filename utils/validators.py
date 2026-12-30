"""وحدة التحقق من المدخلات والملفات وبنية الشهادات."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from config.settings import (
    ALLOWED_IMAGE_EXTENSIONS,
    MAX_IMAGE_DIM,
    MAX_UPLOAD_SIZE_BYTES,
    MIN_IMAGE_DIM,
)


class ValidationError(ValueError):
    """خطأ واضح عند فشل التحقق من مدخلات المستخدم أو بنية البيانات."""


def validate_file_extension(filename: str) -> str:
    """التحقق من أن امتداد الملف المرفوع مسموح به."""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_IMAGE_EXTENSIONS))
        raise ValidationError(
            f"نوع الملف غير مدعوم ({ext or 'بدون امتداد'}). الامتدادات المسموحة: {allowed}"
        )
    return ext


def validate_file_size(size_bytes: int) -> None:
    """التحقق من حجم الملف المرفوع."""
    if size_bytes <= 0:
        raise ValidationError("الملف المرفوع فارغ (0 بايت).")
    if size_bytes > MAX_UPLOAD_SIZE_BYTES:
        max_mb = MAX_UPLOAD_SIZE_BYTES // (1024 * 1024)
        raise ValidationError(
            f"حجم الملف يتجاوز الحد الأقصى المسموح به ({max_mb} ميجابايت)."
        )


def validate_image_dimensions(height: int, width: int) -> None:
    """التحقق من أن أبعاد الصورة مناسبة للتحليل."""
    if height < MIN_IMAGE_DIM or width < MIN_IMAGE_DIM:
        raise ValidationError(
            f"أبعاد الصورة صغيرة جداً ({width}x{height}). الحد الأدنى المطلوب: {MIN_IMAGE_DIM}x{MIN_IMAGE_DIM} بكسل."
        )
    if height > MAX_IMAGE_DIM or width > MAX_IMAGE_DIM:
        raise ValidationError(
            f"أبعاد الصورة كبيرة جداً ({width}x{height}). الحد الأقصى المدعوم: {MAX_IMAGE_DIM}x{MAX_IMAGE_DIM} بكسل."
        )


def validate_certificate_info(cert_info: dict[str, Any]) -> dict[str, str]:
    """التحقق من بيانات الوثيقة الأساسية عند إصدار شهادة."""
    if not isinstance(cert_info, dict):
        raise ValidationError("بيانات الشهادة يجب أن تكون كائن قاموس (dict).")

    doc_name = str(cert_info.get("document_name", "")).strip()
    if not doc_name:
        raise ValidationError("اسم الوثيقة أو نوعها مطلوب لإصدار الشهادة.")
    if len(doc_name) > 200:
        raise ValidationError("اسم الوثيقة طويل جداً (الحد الأقصى 200 حرف).")

    doc_type = str(cert_info.get("document_type", "وثيقة عامة")).strip() or "وثيقة عامة"
    issuer = str(cert_info.get("issuer", "")).strip()
    notes = str(cert_info.get("notes", "")).strip()[:500]
    serial_no = str(cert_info.get("serial_number", "")).strip()[:100]

    return {
        "document_name": doc_name,
        "document_type": doc_type,
        "issuer": issuer,
        "serial_number": serial_no,
        "notes": notes,
    }


def validate_certificate_structure(cert_doc: Any) -> tuple[bool, str]:
    """التحقق من سلامة البنية الأساسية للشهادة قبل التحقق من التوقيع."""
    if not isinstance(cert_doc, dict):
        return False, "بنية الشهادة غير صالحة: يجب أن تكون JSON object."

    if "payload" not in cert_doc or "signature" not in cert_doc:
        return False, "بنية الشهادة ناقصة: الحقول payload و signature مطلوبة."

    payload = cert_doc.get("payload")
    if not isinstance(payload, dict):
        return False, "بنية الحقل payload غير صالحة."

    required_fields = [
        "certificate_id",
        "document_name",
        "issued_at",
        "fingerprint",
        "algorithm_version",
        "system_version",
    ]
    missing = [f for f in required_fields if f not in payload or not payload[f]]
    if missing:
        return False, f"بنية الشهادة ناقصة الحقول: {', '.join(missing)}"

    if not isinstance(cert_doc.get("signature"), str) or len(cert_doc["signature"]) < 16:
        return False, "صيغة التوقيع الرقمي غير صالحة."

    if not isinstance(payload.get("fingerprint"), dict):
        return False, "بنية البصمة المسجلة داخل الشهادة غير صالحة."

    return True, "بنية الشهادة سليمة."
