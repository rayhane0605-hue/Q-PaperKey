"""
Q-PaperKey — التطبيق الرئيسي (Streamlit, عربي RTL, متجاوب) — دور هشام.

يستورد وظائف التحليل والتشفير من:
- fiber_vision.py (صهيب)
- crypto_engine.py (يوسف)
- ai_module.py (طبقة الذكاء الاصطناعي القابلة للتوسع)
دون إعادة كتابتها.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from ai_module import get_ai_status
from config.settings import (
    APP_NAME,
    APP_TITLE_AR,
    DEFAULT_ISSUER,
    DEFAULT_MODE,
    ENV_PRIVATE_KEY_PEM,
    ENV_PUBLIC_KEY_PEM,
    FINGERPRINT_ALGO_VERSION,
    KEYS_DIR,
    LOGO_PATH,
    MAX_UPLOAD_SIZE_MB,
    PRIVATE_KEY_PATH,
    PUBLIC_KEY_PATH,
    SAMPLES_DIR,
    SIGNATURE_ALGORITHM,
    SIMILARITY_INCONCLUSIVE_LOW,
    SIMILARITY_MATCH_THRESHOLD,
    STYLE_PATH,
    SYSTEM_VERSION,
)
from crypto_engine import (
    CryptoEngineError,
    build_geometric_fingerprint,
    build_qr_payload,
    compare_fingerprints,
    decode_qr_from_image,
    generate_keys,
    generate_qr_bytes,
    issue_certificate,
    parse_qr_payload,
    verify_certificate,
)
from fiber_vision import FiberVisionError, extract_fibers_data
from utils.helpers import (
    fetch_certificate_by_id,
    get_audit_logs,
    get_dashboard_metrics,
    init_audit_db,
    log_audit_event,
    store_certificate_record,
)

# ---- إعداد الصفحة ----
st.set_page_config(
    page_title=f"{APP_NAME} | التحقق من بصمة ألياف الورق",
    page_icon=str(LOGO_PATH) if LOGO_PATH.exists() else "🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_css() -> None:
    if STYLE_PATH.exists():
        css = STYLE_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def _ensure_keys_exist() -> tuple[bool, str]:
    """التحقق من توفر المفاتيح (متغير بيئة أو ملف محلي) دون عرض المفتاح الخاص أبداً."""
    if os.getenv(ENV_PRIVATE_KEY_PEM, "").strip() or os.getenv(ENV_PUBLIC_KEY_PEM, "").strip():
        return True, "مفاتيح التوقيع/التحقق محمّلة بأمان من متغيرات البيئة."
    if PUBLIC_KEY_PATH.exists() and PRIVATE_KEY_PATH.exists():
        return True, "تم العثور على زوج مفاتيح محلي في keys/ (المفتاح الخاص محمي ولا يُعرض)."
    if PUBLIC_KEY_PATH.exists():
        return True, "يتوفر المفتاح العام للتحقق فقط (بيئة فحص آمنة منفصلة عن الإصدار)."
    return False, "لم يتم إنشاء المفاتيح بعد."


def _keys_ready_for_issuing() -> bool:
    return bool(os.getenv(ENV_PRIVATE_KEY_PEM, "").strip()) or PRIVATE_KEY_PATH.exists()


@st.cache_data(show_spinner=False)
def _cached_analyze(image_bytes: bytes, um_per_pixel: float | None) -> dict[str, Any]:
    """تحليل الصورة مع caching يعتمد على بايتات الصورة والمعايرة للحفاظ على صحة النتائج."""
    return extract_fibers_data(image_bytes, um_per_pixel=um_per_pixel)


def _bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _mode_badge(mode: str) -> str:
    if mode == "DEMO":
        return '<span class="qpk-badge-demo">وضع تجريبي DEMO — عينات توضيحية</span>'
    return '<span class="qpk-badge-real">وضع حقيقي REAL — صور مرفوعة فقط</span>'


def _plot_fiber_distributions(result: dict[str, Any]) -> None:
    fibers = result["fibers"]
    df = pd.DataFrame(fibers)
    unit = result["stats"]["unit"]
    unit_ar = "ميكرومتر" if unit == "micrometers" else "بكسل"

    c1, c2 = st.columns(2)
    with c1:
        fig_len = px.histogram(
            df,
            x="length",
            nbins=18,
            title=f"توزيع أطوال الألياف ({unit_ar})",
            labels={"length": f"الطول التقديري ({unit_ar})", "count": "العدد"},
            color_discrete_sequence=["#2dd4bf"],
        )
        fig_len.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(18,30,52,0.5)")
        st.plotly_chart(fig_len, use_container_width=True)

    with c2:
        fig_wid = px.histogram(
            df,
            x="width",
            nbins=15,
            title=f"توزيع عروض الألياف ({unit_ar})",
            labels={"width": f"العرض التقديري ({unit_ar})", "count": "العدد"},
            color_discrete_sequence=["#38bdf8"],
        )
        fig_wid.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(18,30,52,0.5)")
        st.plotly_chart(fig_wid, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        fig_ang = px.histogram(
            df,
            x="angle",
            nbins=18,
            range_x=[0, 180],
            title="توزيع زوايا واتجاهات الألياف (درجة)",
            labels={"angle": "الزاوية (°)", "count": "العدد"},
            color_discrete_sequence=["#a78bfa"],
        )
        fig_ang.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(18,30,52,0.5)")
        st.plotly_chart(fig_ang, use_container_width=True)

    with c4:
        centers_df = pd.DataFrame(
            {
                "x": [c[0] for c in df["center"]],
                "y": [c[1] for c in df["center"]],
                "length": df["length"],
            }
        )
        fig_pts = px.scatter(
            centers_df,
            x="x",
            y="y",
            size="length",
            title=f"توزيع مراكز الألياف ({unit_ar})",
            labels={"x": f"X ({unit_ar})", "y": f"Y ({unit_ar})", "length": "الطول"},
            color="length",
            color_continuous_scale="Teal",
        )
        fig_pts.update_yaxes(autorange="reversed")
        fig_pts.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(18,30,52,0.5)")
        st.plotly_chart(fig_pts, use_container_width=True)


def _plot_similarity_breakdown(component_scores: dict[str, float], overall: float) -> None:
    label_map = {
        "length": "الأطوال النسبية",
        "width": "العروض النسبية",
        "aspect": "نسبة الطول/العرض",
        "angle_hist": "توزيع الزوايا",
        "pairwise_angle": "الفروقات الزاوية",
        "pairwise_dist": "المسافات بين المراكز",
        "global_stats": "الإحصاءات العامة",
        "count_density": "كثافة العدد",
    }
    labels = [label_map.get(k, k) for k in component_scores]
    vals = [round(v * 100, 1) for v in component_scores.values()]

    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=vals,
                marker_color="#2dd4bf",
                text=[f"{v}%" for v in vals],
                textposition="auto",
            )
        ]
    )
    fig.add_hline(
        y=SIMILARITY_MATCH_THRESHOLD * 100,
        line_dash="dash",
        line_color="#10b981",
        annotation_text=f"عتبة التطابق ({SIMILARITY_MATCH_THRESHOLD:.0%})",
    )
    fig.add_hline(
        y=SIMILARITY_INCONCLUSIVE_LOW * 100,
        line_dash="dot",
        line_color="#f59e0b",
        annotation_text=f"حد المنطقة غير الحاسمة ({SIMILARITY_INCONCLUSIVE_LOW:.0%})",
    )
    fig.update_layout(
        title=f"تفصيل تشابه البصمة الهندسية-الإحصائية (الإجمالي: {overall:.1%})",
        yaxis=dict(range=[0, 105], title="نسبة التشابه %"),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(18,30,52,0.5)",
    )
    st.plotly_chart(fig, use_container_width=True)


def _list_demo_samples() -> dict[str, Path]:
    if not SAMPLES_DIR.exists():
        return {}
    mapping = {
        "sample_paper_A.png": "عينة أ — قياسية (تجريبية)",
        "sample_paper_A_lighting.png": "عينة أ — إضاءة وتباين مختلف (تجريبية)",
        "sample_paper_B.png": "عينة ب — ورقة مختلفة تماماً (تجريبية)",
    }
    found: dict[str, Path] = {}
    for p in sorted(SAMPLES_DIR.glob("*.png")):
        found[mapping.get(p.name, p.name)] = p
    return found


def _select_image_bytes(mode: str, key_prefix: str) -> tuple[bytes | None, str | None]:
    """اختيار صورة عبر الرفع (في الوضعين) أو من العينات التجريبية (في DEMO فقط)."""
    if mode == "DEMO":
        src_choice = st.radio(
            "مصدر الصورة:",
            ["استخدام عينة تجريبية (DEMO)", "رفع صورة جديدة من الجهاز"],
            horizontal=True,
            key=f"{key_prefix}_src",
        )
        if src_choice == "استخدام عينة تجريبية (DEMO)":
            samples = _list_demo_samples()
            if not samples:
                st.warning("لا توجد عينات تجريبية في مجلد data/samples/.")
                return None, None
            label = st.selectbox("اختر عينة تجريبية:", list(samples.keys()), key=f"{key_prefix}_sample")
            path = samples[label]
            return path.read_bytes(), path.name

    uploaded = st.file_uploader(
        f"ارفع صورة مجهرية للورقة (الحد الأقصى {MAX_UPLOAD_SIZE_MB} ميجابايت)",
        type=["png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"],
        key=f"{key_prefix}_upload",
    )
    if uploaded is None:
        return None, None
    return uploaded.getvalue(), uploaded.name


# ---- الصفحات ----
def page_home(mode: str) -> None:
    st.markdown(
        f"""
        <div class="qpk-hero">
            <p class="qpk-title">{APP_NAME} — {APP_TITLE_AR}</p>
            <p class="qpk-subtitle">
                نظام بحثي تجريبي يجمع بين تحليل الصور المجهرية لألياف الورق، واستخراج بصمة هندسية-إحصائية،
                وتوقيع الشهادات رقمياً عبر ECDSA-SHA256 مع رمز QR، مع فصل علمي واضح بين سلامة التوقيع الرقمي
                ومطابقة الورقة الفيزيائية.
            </p>
            <div style="margin-top:0.8rem;">{_mode_badge(mode)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    metrics = get_dashboard_metrics()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("الشهادات المصدرة (محلياً)", metrics["total_certificates"])
    k2.metric("عمليات التحقق المنفذة", metrics["total_verifications"])
    k3.metric("تحليلات الألياف المنفذة", metrics["total_analyses"])
    k4.metric("إصدار النظام", SYSTEM_VERSION)

    st.subheader("كيف يعمل النظام؟")
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown('<div class="qpk-card"><b>1. التصوير والتحليل</b><br>معالجة الصورة المجهرية (CLAHE، عتبة Otsu، Skeletonization) لاستخراج طول وعرض واتجاه ومركز كل ليفة.</div>', unsafe_allow_html=True)
    c2.markdown('<div class="qpk-card"><b>2. البصمة الهندسية</b><br>بناء بصمة إحصائية من توزيعات جميع الألياف المكتشفة، مستقرة نسبياً أمام الإضاءة والدوران والتكبير.</div>', unsafe_allow_html=True)
    c3.markdown('<div class="qpk-card"><b>3. الشهادة والتوقيع</b><br>توقيع بيانات الوثيقة والبصمة بصيغة Canonical JSON باستخدام مفتاح ECDSA الخاص وتوليد QR دون المفتاح الخاص.</div>', unsafe_allow_html=True)
    c4.markdown('<div class="qpk-card"><b>4. التحقق المنفصل</b><br>التحقق من التوقيع بالمفتاح العام، ومقارنة البصمة الجديدة بالمسجلة مع دعم القرار غير الحاسم.</div>', unsafe_allow_html=True)

    st.info(
        "تنبيه علمي وأمني: هذا نموذج تجريبي لا يدّعي إثبات الأصالة 100%. رمز QR قابل للنسخ ولا يثبت أصالة الورقة وحده، "
        "لذلك يفصل النظام دائماً بين صحة التوقيع الرقمي وتطابق البصمة الفيزيائية."
    )


def page_dashboard(mode: str) -> None:
    st.header("لوحة التحكم (Dashboard)")
    st.markdown(_mode_badge(mode), unsafe_allow_html=True)

    metrics = get_dashboard_metrics()
    keys_ok, keys_msg = _ensure_keys_exist()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("إجمالي الشهادات المحفوظة", metrics["total_certificates"])
    m2.metric("إجمالي الفحوصات", metrics["total_verifications"])
    m3.metric("عمليات وضع DEMO", metrics["demo_events"])
    m4.metric("عمليات وضع REAL", metrics["real_events"])

    st.markdown(f'<div class="qpk-card"><b>حالة المفاتيح:</b> {keys_msg}<br><b>آخر عملية مسجلة:</b> {metrics["last_event_time"] or "لا توجد عمليات مسجلة بعد."}</div>', unsafe_allow_html=True)

    logs = get_audit_logs(limit=50)
    if not logs:
        st.info("لا توجد بيانات عمليات فعلية بعد. استخدم صفحات «تحليل الورق» أو «إصدار شهادة» أو «التحقق» لتوليد سجلات حقيقية.")
        return

    df_logs = pd.DataFrame(logs)
    c1, c2 = st.columns(2)
    with c1:
        counts = df_logs["event_type"].value_counts().reset_index()
        counts.columns = ["event_type", "count"]
        fig = px.bar(counts, x="event_type", y="count", title="توزيع العمليات المنفذة فعلياً", color_discrete_sequence=["#38bdf8"])
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(18,30,52,0.5)")
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        ver_df = df_logs[df_logs["similarity_score"].notna()]
        if not ver_df.empty:
            fig_s = px.line(ver_df.iloc[::-1], x="timestamp", y="similarity_score", markers=True, title="درجات التشابه في الفحوصات الفعلية")
            fig_s.update_yaxes(range=[0, 1])
            fig_s.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(18,30,52,0.5)")
            st.plotly_chart(fig_s, use_container_width=True)
        else:
            st.info("لم تُسجل عمليات مقارنة بصمات بعد لعرض منحنى التشابه.")

    st.subheader("آخر العمليات")
    st.dataframe(df_logs[["timestamp", "event_type", "mode", "certificate_id", "signature_status", "fingerprint_status", "similarity_score"]].head(10), use_container_width=True)


def page_analyze(mode: str) -> None:
    st.header("تحليل الورق المجهرية (Fiber Vision)")
    st.markdown(_mode_badge(mode), unsafe_allow_html=True)

    img_bytes, img_name = _select_image_bytes(mode, "analyze")
    use_cal = st.checkbox("إدخال معايرة المجهر (ميكرومتر لكل بكسل)", value=False)
    um_per_px: float | None = None
    if use_cal:
        um_per_px = st.number_input("ميكرومتر لكل بكسل (µm/px)", min_value=0.01, max_value=100.0, value=1.0, step=0.05)

    if img_bytes is None:
        st.info("اختر عينة تجريبية (في وضع DEMO) أو ارفع صورة مجهرية لبدء التحليل.")
        return

    if st.button("بدء تحليل الألياف", type="primary", use_container_width=True):
        with st.spinner("جارٍ معالجة الصورة واستخراج الألياف والهيكل العظمي..."):
            try:
                res = _cached_analyze(img_bytes, um_per_px)
                st.session_state["last_analysis"] = res
                st.session_state["last_analysis_bytes"] = img_bytes
                st.session_state["last_analysis_name"] = img_name
                log_audit_event(
                    event_type="analyze",
                    mode=mode,
                    details=f"ملف: {img_name} | ألياف: {res['stats']['count']} | وحدة: {res['stats']['unit']}",
                )
            except FiberVisionError as exc:
                st.error(f"فشل التحليل: {exc}")
                return

    res = st.session_state.get("last_analysis")
    if not res:
        return

    stats = res["stats"]
    unit_ar = "ميكرومتر" if stats["unit"] == "micrometers" else "بكسل"
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("عدد الألياف المكتشفة", stats["count"])
    m2.metric(f"متوسط الطول ({unit_ar})", stats["mean_length"])
    m3.metric(f"متوسط العرض ({unit_ar})", stats["mean_width"])
    m4.metric("متوسط الاتجاه (°)", stats["mean_angle"])

    for w in res["warnings"]:
        st.warning(w)

    st.subheader("نتائج المعالجة البصرية")
    raw_np = cv2.imdecode(np.frombuffer(st.session_state["last_analysis_bytes"], np.uint8), cv2.IMREAD_COLOR)
    c1, c2, c3 = st.columns(3)
    c1.image(_bgr_to_rgb(raw_np), caption="الصورة الأصلية", use_container_width=True)
    c2.image(res["skeleton_image"], caption="الهيكل العظمي (Skeleton)", use_container_width=True, clamp=True)
    c3.image(_bgr_to_rgb(res["overlay_image"]), caption="الألياف والمراكز المكتشفة", use_container_width=True)

    st.subheader("الرسوم البيانية لتوزيعات العينة")
    _plot_fiber_distributions(res)

    with st.expander("عرض جدول خصائص الألياف المستخرجة"):
        st.dataframe(pd.DataFrame(res["fibers"]), use_container_width=True)


def page_issue(mode: str) -> None:
    st.header("إصدار شهادة رقمية موقعة + QR")
    st.markdown(_mode_badge(mode), unsafe_allow_html=True)

    if not _keys_ready_for_issuing():
        st.warning("لا يتوفر مفتاح خاص للتوقيع حالياً.")
        if st.button("توليد زوج مفاتيح ECDSA جديد محلياً (في keys/)"):
            priv, pub = generate_keys(KEYS_DIR, overwrite=False)
            st.success(f"تم إنشاء المفاتيح بنجاح في {KEYS_DIR.name}/. المفتاح الخاص محمي ولا يُعرض في الواجهة.")
            st.rerun()
        st.stop()

    with st.form("issue_form"):
        c1, c2 = st.columns(2)
        doc_name = c1.text_input("اسم الوثيقة *", placeholder="مثال: شهادة تخرج أصلية")
        doc_type = c2.selectbox("نوع الوثيقة", ["وثيقة رسمية", "شهادة جامعية", "عقد قانوني", "فاتورة أصلية", "عينة بحثية"])
        c3, c4 = st.columns(2)
        issuer = c3.text_input("الجهة المصدرة", value=DEFAULT_ISSUER)
        serial_no = c4.text_input("الرقم التسلسلي (اختياري)")
        notes = st.text_area("ملاحظات إضافية (اختياري)", max_chars=500)
        submitted = st.form_submit_button("تثبيت البيانات والانتقال لاختيار الصورة")

    img_bytes, img_name = _select_image_bytes(mode, "issue")
    if st.button("تحليل الصورة وإصدار الشهادة الموقعة", type="primary", use_container_width=True):
        if not doc_name.strip():
            st.error("يرجى إدخال اسم الوثيقة أولاً.")
            return
        if img_bytes is None:
            st.error("يرجى اختيار صورة العينة أولاً.")
            return
        with st.spinner("جارٍ تحليل الألياف وبناء البصمة وتوقيع الشهادة..."):
            try:
                analysis = _cached_analyze(img_bytes, None)
                fp = build_geometric_fingerprint(analysis["fibers"], analysis["image_shape"])
                cert_doc = issue_certificate(
                    {
                        "document_name": doc_name,
                        "document_type": doc_type,
                        "issuer": issuer,
                        "serial_number": serial_no,
                        "notes": notes,
                    },
                    fp,
                    mode=mode,
                )
                qr_payload = build_qr_payload(cert_doc)
                qr_bytes = generate_qr_bytes(qr_payload)
                store_certificate_record(cert_doc, mode=mode, fiber_count=analysis["stats"]["count"])
                log_audit_event(
                    event_type="issue",
                    mode=mode,
                    certificate_id=cert_doc["payload"]["certificate_id"],
                    signature_status="valid",
                    details=f"وثيقة: {doc_name} | ألياف: {analysis['stats']['count']}",
                )
                st.session_state["issued_cert"] = cert_doc
                st.session_state["issued_qr_bytes"] = qr_bytes
                st.session_state["issued_qr_payload"] = qr_payload
                st.success("تم إصدار الشهادة وتوقيعها وحفظها محلياً بنجاح!")
            except (FiberVisionError, CryptoEngineError, ValueError) as exc:
                st.error(f"تعذّر إصدار الشهادة: {exc}")
                return

    cert = st.session_state.get("issued_cert")
    if cert:
        cid = cert["payload"]["certificate_id"]
        c1, c2 = st.columns([2, 1])
        with c1:
            st.markdown(
                f"""
                <div class="qpk-card">
                    <b>معرّف الشهادة:</b> <code>{cid}</code><br>
                    <b>الوثيقة:</b> {cert["payload"]["document_name"]} ({cert["payload"]["document_type"]})<br>
                    <b>الجهة المصدرة:</b> {cert["payload"]["issuer"]}<br>
                    <b>تاريخ الإصدار:</b> {cert["payload"]["issued_at"]}<br>
                    <b>خوارزمية التوقيع:</b> {SIGNATURE_ALGORITHM}<br>
                    <b>خوارزمية البصمة:</b> {FINGERPRINT_ALGO_VERSION}<br>
                    <b>هاش البصمة (SHA-256):</b> <code>{cert["payload"]["fingerprint"]["digest_sha256"][:24]}...</code>
                </div>
                """,
                unsafe_allow_html=True,
            )
            cert_json_bytes = json.dumps(cert, ensure_ascii=False, indent=2).encode("utf-8")
            st.download_button(
                "تنزيل الشهادة الموقعة (JSON)",
                data=cert_json_bytes,
                file_name=f"{cid}.json",
                mime="application/json",
            )
        with c2:
            st.image(st.session_state["issued_qr_bytes"], caption="رمز QR (بدون المفتاح الخاص)", use_container_width=True)
            st.download_button(
                "تنزيل صورة QR (PNG)",
                data=st.session_state["issued_qr_bytes"],
                file_name=f"{cid}_qr.png",
                mime="image/png",
            )


def page_verify(mode: str) -> None:
    st.header("التحقق من الشهادة وبصمة الورقة")
    st.markdown(_mode_badge(mode), unsafe_allow_html=True)

    c_left, c_right = st.columns(2)
    with c_left:
        st.subheader("1) بيانات الشهادة أو QR")
        qr_img_file = st.file_uploader("ارفع صورة رمز QR (اختياري)", type=["png", "jpg", "jpeg"], key="ver_qr_img")
        cert_json_file = st.file_uploader("ارفع ملف الشهادة JSON (اختياري)", type=["json"], key="ver_cert_json")
        if mode == "DEMO" and st.session_state.get("issued_cert"):
            use_last = st.checkbox("استخدام آخر شهادة مُصدرة في هذه الجلسة (DEMO)", value=False)
        else:
            use_last = False

    with c_right:
        st.subheader("2) صورة الورقة المراد فحصها")
        live_bytes, live_name = _select_image_bytes(mode, "verify")

    if st.button("تنفيذ التحقق والمقارنة", type="primary", use_container_width=True):
        cert_doc: dict[str, Any] | None = None
        expected_cert_id: str | None = None

        if qr_img_file is not None:
            try:
                qr_raw_text = decode_qr_from_image(qr_img_file.getvalue())
                parsed_qr = parse_qr_payload(qr_raw_text)
                if "payload" in parsed_qr and "signature" in parsed_qr:
                    cert_doc = parsed_qr
                else:
                    expected_cert_id = str(parsed_qr.get("id", ""))
                    if expected_cert_id:
                        cert_doc = fetch_certificate_by_id(expected_cert_id)
                        st.info(f"تمت قراءة معرّف الشهادة من QR: `{expected_cert_id}`")
            except Exception as exc:
                st.error(f"فشل قراءة QR: {exc}")
                return

        if cert_json_file is not None:
            try:
                cert_doc = json.loads(cert_json_file.getvalue().decode("utf-8"))
            except Exception as exc:
                st.error(f"ملف الشهادة JSON غير صالح: {exc}")
                return

        if cert_doc is None and use_last:
            cert_doc = st.session_state.get("issued_cert")

        if cert_doc is None:
            st.error("تعذّر العثور على الشهادة. ارفع ملف JSON للشهادة أو تأكد من وجودها في السجل المحلي.")
            return

        live_fp = None
        if live_bytes is not None:
            with st.spinner("جارٍ تحليل صورة الورقة الجديدة ومقارنة البصمتين..."):
                try:
                    live_analysis = _cached_analyze(live_bytes, None)
                    live_fp = build_geometric_fingerprint(live_analysis["fibers"], live_analysis["image_shape"])
                except FiberVisionError as exc:
                    st.error(f"تعذّر تحليل صورة الورقة المراد فحصها: {exc}")
                    return

        ver = verify_certificate(
            cert_doc,
            live_fp,
            expected_cert_id=expected_cert_id,
        )
        log_audit_event(
            event_type="verify",
            mode=mode,
            certificate_id=ver.get("certificate_id"),
            signature_status=ver.get("signature_status"),
            fingerprint_status=ver.get("fingerprint_status"),
            similarity_score=ver.get("similarity_score"),
            decision=ver.get("final_code"),
            details=f"ملف: {live_name or 'بدون صورة'}",
        )

        # عرض التشخيصين بشكل منفصل تماماً
        col_sig, col_fp = st.columns(2)
        with col_sig:
            cls = "qpk-status-ok" if ver["signature_valid"] else "qpk-status-bad"
            label_sig = "صحيح ✅" if ver["signature_valid"] else "غير صحيح ❌"
            st.markdown(f'<div class="{cls}"><b>التوقيع الرقمي:</b> {label_sig}<br>{ver["signature_message"]}</div>', unsafe_allow_html=True)

        with col_fp:
            fps = ver["fingerprint_status"]
            if fps == "matched":
                cls_fp, label_fp = "qpk-status-ok", "متطابقة بدرجة كافية تجريبياً"
            elif fps == "inconclusive":
                cls_fp, label_fp = "qpk-status-warn", "غير حاسمة — تحتاج مراجعة"
            elif fps == "mismatched":
                cls_fp, label_fp = "qpk-status-bad", "غير متطابقة"
            else:
                cls_fp, label_fp = "qpk-status-warn", "غير متاحة"
            st.markdown(f'<div class="{cls_fp}"><b>البصمة الفيزيائية:</b> {label_fp}<br>{ver.get("fingerprint_message", "")}</div>', unsafe_allow_html=True)

        st.markdown(f'<div class="qpk-card"><b>القرار النهائي:</b> {ver["final_decision"]}<br><small>{ver["disclaimer"]}</small></div>', unsafe_allow_html=True)

        if ver.get("component_scores") and ver.get("similarity_score") is not None:
            _plot_similarity_breakdown(ver["component_scores"], ver["similarity_score"])


def page_logs(mode: str) -> None:
    st.header("سجل العمليات المحلي (Audit Log)")
    st.markdown(_mode_badge(mode), unsafe_allow_html=True)
    st.warning(
        "ملاحظة تخزين مهمة: يستخدم هذا النموذج قاعدة SQLite محلية لحفظ السجلات والشهادات. "
        "على منصات الاستضافة المؤقتة (مثل Streamlit Community Cloud)، قد يُمسح التخزين المحلي عند إعادة تشغيل التطبيق ولا يُعد قاعدة بيانات إنتاجية دائمة."
    )
    logs = get_audit_logs(limit=200)
    if not logs:
        st.info("لا توجد عمليات مسجلة بعد.")
        return
    df = pd.DataFrame(logs)
    st.dataframe(df, use_container_width=True)
    csv_data = df.to_csv(index=False).encode("utf-8-sig")
    st.download_button("تنزيل السجل بصيغة CSV", data=csv_data, file_name="qpaperkey_audit_log.csv", mime="text/csv")


def page_about() -> None:
    st.header("حول مشروع Q-PaperKey")
    ai_info = get_ai_status()
    st.markdown(
        f"""
        <div class="qpk-card">
            <h4>الفكرة والأهداف</h4>
            نموذج بحثي تجريبي للتحقق من عدم تطابق أو تلاعب الورق المادي عبر دمج تحليل ألياف الورق المجهرية مع
            التوقيع الرقمي ECDSA-SHA256 ورموز QR. لا يدّعي النظام إثبات الأصالة 100% أو استحالة الاستنساخ.
        </div>
        <div class="qpk-card">
            <h4>الفريق والأدوار المدمجة</h4>
            <ul>
                <li><b>صهيب (Fiber Vision):</b> المعالجة المجهرية، إزالة الضوضاء، Skeletonization، واستخراج خصائص الألياف (<code>fiber_vision.py</code>).</li>
                <li><b>يوسف (Crypto & Fingerprint):</b> البصمة الهندسية-الإحصائية، مفاتيح ECDSA، Canonical JSON، QR، والتحقق المنفصل (<code>crypto_engine.py</code>).</li>
                <li><b>هشام (Application & UI):</b> الواجهة العربية RTL المتجاوبة، لوحة التحكم، الرسوم البيانية، وتدفقات الإصدار والتحقق (<code>app.py</code>).</li>
            </ul>
        </div>
        <div class="qpk-card">
            <h4>حالة الذكاء الاصطناعي (شفافية علمية)</h4>
            <ul>
                <li><b>الرؤية الحاسوبية التقليدية (CV):</b> {ai_info["traditional_cv"]}</li>
                <li><b>التعلم الآلي الإحصائي (ML):</b> {ai_info["statistical_ml"]}</li>
                <li><b>التعلم العميق (DL):</b> {ai_info["deep_learning"]}</li>
            </ul>
        </div>
        <div class="qpk-card">
            <h4>القيود العلمية المعروفة</h4>
            <ul>
                <li>طول الـ Skeleton يمثل تقديراً رقمياً ولا يساوي دائماً الطول الفيزيائي الحقيقي.</li>
                <li>الألياف المتقاطعة أو المتشابكة قد تظهر كعنصر متصل واحد.</li>
                <li>القيم تُقاس بالبكسل ما لم تُدخل معايرة المجهر (µm/px).</li>
                <li>دقة المطابقة تتأثر بالإضاءة والتكبير والتركيز وزاوية التصوير ونوع المجهر.</li>
            </ul>
            <b>إصدار النظام:</b> {SYSTEM_VERSION} | <b>خوارزمية البصمة:</b> {FINGERPRINT_ALGO_VERSION} | <b>التوقيع:</b> {SIGNATURE_ALGORITHM}
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    _inject_css()
    init_audit_db()

    with st.sidebar:
        if LOGO_PATH.exists():
            st.image(str(LOGO_PATH), width=110)
        st.title(APP_NAME)
        mode = st.radio(
            "وضع التشغيل:",
            ["DEMO", "REAL"],
            index=0 if DEFAULT_MODE == "DEMO" else 1,
            help="DEMO يوفر عينات توضيحية. REAL يعتمد على الصور المرفوعة فقط دون أي نتائج تجريبية.",
        )
        page = st.selectbox(
            "التنقل:",
            [
                "الرئيسية",
                "لوحة التحكم",
                "تحليل الورق",
                "إصدار شهادة",
                "التحقق",
                "سجل العمليات",
                "حول المشروع",
            ],
        )
        st.divider()
        keys_ok, _ = _ensure_keys_exist()
        st.caption(f"المفاتيح: {'جاهزة ✅' if keys_ok else 'غير منشأة ⚠️'}")
        st.caption(f"الإصدار: {SYSTEM_VERSION}")

    if page == "الرئيسية":
        page_home(mode)
    elif page == "لوحة التحكم":
        page_dashboard(mode)
    elif page == "تحليل الورق":
        page_analyze(mode)
    elif page == "إصدار شهادة":
        page_issue(mode)
    elif page == "التحقق":
        page_verify(mode)
    elif page == "سجل العمليات":
        page_logs(mode)
    elif page == "حول المشروع":
        page_about()


if __name__ == "__main__":
    main()
