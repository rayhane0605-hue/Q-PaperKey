"""ترميز وفك ترميز رموز QR Code مع دعم تلقائي لمكتبة qrcode أو مشفر بايثون مدمج."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

try:
    import qrcode  # type: ignore
    HAS_QRCODE_LIB = True
except ImportError:
    HAS_QRCODE_LIB = False

try:
    from pyzbar.pyzbar import decode as pyzbar_decode  # type: ignore
    HAS_PYZBAR = True
except ImportError:
    HAS_PYZBAR = False


# ---- مشفر QR احتياطي نقي ببايثون (Model 2، وضع Byte، تصحيح خطأ L) ----
# يدعم الإصدارات 1..10 (حتى 271 بايت) لبيانات معرّف الشهادة أو الروابط القصيرة
# أما الحمولات الكبيرة فتستخدم مكتبة qrcode في بيئة الإنتاج.
_QR_V_PARAMS_L: dict[int, tuple[int, int, int, int, list[int]]] = {
    # version: (size, data_codewords, ec_codewords_per_block, num_blocks, align_coords)
    1: (21, 19, 7, 1, []),
    2: (25, 34, 10, 1, [6, 18]),
    3: (29, 55, 15, 1, [6, 22]),
    4: (33, 80, 20, 1, [6, 26]),
    5: (37, 108, 26, 1, [6, 30]),
    6: (41, 136, 18, 2, [6, 34]),
    7: (45, 156, 20, 2, [6, 22, 38]),
    8: (49, 194, 24, 2, [6, 24, 42]),
    9: (53, 232, 30, 2, [6, 26, 46]),
    10: (57, 274, 18, 4, [6, 28, 50]),
}

_GF_EXP = [0] * 512
_GF_LOG = [0] * 256


def _init_gf() -> None:
    x = 1
    for i in range(255):
        _GF_EXP[i] = x
        _GF_LOG[x] = i
        x <<= 1
        if x & 0x100:
            x ^= 0x11D
    for i in range(255, 512):
        _GF_EXP[i] = _GF_EXP[i - 255]


_init_gf()


def _gf_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return _GF_EXP[_GF_LOG[a] + _GF_LOG[b]]


def _rs_generator_poly(degree: int) -> list[int]:
    g = [1]
    for i in range(degree):
        ng = [0] * (len(g) + 1)
        root = _GF_EXP[i]
        for j, coef in enumerate(g):
            ng[j] ^= coef
            ng[j + 1] ^= _gf_mul(coef, root)
        g = ng
    return g


def _rs_encode(data: list[int], ec_len: int) -> list[int]:
    gen = _rs_generator_poly(ec_len)
    buf = data + [0] * ec_len
    for i in range(len(data)):
        coef = buf[i]
        if coef != 0:
            for j in range(1, len(gen)):
                buf[i + j] ^= _gf_mul(gen[j], coef)
    return buf[len(data):]


def _bch_format_bits(ec_level_bits: int, mask_pattern: int) -> int:
    data = (ec_level_bits << 3) | mask_pattern
    rem = data << 10
    poly = 0b10100110111
    for i in range(14, 9, -1):
        if rem & (1 << i):
            rem ^= poly << (i - 10)
    return ((data << 10) | rem) ^ 0b101010000010010


def _bch_version_bits(version: int) -> int:
    rem = version << 12
    poly = 0b1111100100101
    for i in range(17, 11, -1):
        if rem & (1 << i):
            rem ^= poly << (i - 12)
    return (version << 12) | rem


def _encode_qr_matrix_fallback(text: str) -> np.ndarray:
    raw = text.encode("utf-8")
    chosen_v = None
    for v in sorted(_QR_V_PARAMS_L):
        _, data_cw, _, _, _ = _QR_V_PARAMS_L[v]
        cc_bits = 8 if v <= 9 else 16
        max_bytes = (data_cw * 8 - 4 - cc_bits) // 8
        if len(raw) <= max_bytes:
            chosen_v = v
            break
    if chosen_v is None:
        raise ValueError(
            "النص طويل جداً للمشفر الاحتياطي. ثبّت مكتبة qrcode لدعم حمولات أكبر أو خزّن معرّف الشهادة في QR."
        )

    size, data_cw, ec_cw, n_blocks, aligns = _QR_V_PARAMS_L[chosen_v]
    cc_bits = 8 if chosen_v <= 9 else 16

    bits: list[int] = []
    def push(val: int, length: int) -> None:
        for i in range(length - 1, -1, -1):
            bits.append((val >> i) & 1)

    push(0b0100, 4)  # Byte mode
    push(len(raw), cc_bits)
    for b in raw:
        push(b, 8)
    rem_bits = data_cw * 8 - len(bits)
    push(0, min(4, rem_bits))
    while len(bits) % 8 != 0:
        bits.append(0)

    data_bytes = [
        int("".join(str(b) for b in bits[i:i + 8]), 2)
        for i in range(0, len(bits), 8)
    ]
    pad_cycle = [0xEC, 0x11]
    idx = 0
    while len(data_bytes) < data_cw:
        data_bytes.append(pad_cycle[idx % 2])
        idx += 1

    # تقسيم إلى كتل (Blocks) مع دعم التوزيع المتوازن
    short_len = data_cw // n_blocks
    n_long = data_cw % n_blocks
    blocks: list[list[int]] = []
    ec_blocks: list[list[int]] = []
    pos = 0
    for b in range(n_blocks):
        blen = short_len + (1 if b >= n_blocks - n_long else 0)
        blk = data_bytes[pos:pos + blen]
        pos += blen
        blocks.append(blk)
        ec_blocks.append(_rs_encode(blk, ec_cw))

    codewords: list[int] = []
    max_blen = max(len(b) for b in blocks)
    for i in range(max_blen):
        for blk in blocks:
            if i < len(blk):
                codewords.append(blk[i])
    for i in range(ec_cw):
        for eblk in ec_blocks:
            codewords.append(eblk[i])

    bitstream: list[int] = []
    for cw in codewords:
        for i in range(7, -1, -1):
            bitstream.append((cw >> i) & 1)

    mat = np.zeros((size, size), dtype=np.uint8)
    reserved = np.zeros((size, size), dtype=bool)

    def set_mod(r: int, c: int, val: int, res: bool = True) -> None:
        if 0 <= r < size and 0 <= c < size:
            mat[r, c] = val
            if res:
                reserved[r, c] = True

    def place_finder(r0: int, c0: int) -> None:
        for r in range(-1, 8):
            for c in range(-1, 8):
                rr, cc = r0 + r, c0 + c
                if 0 <= rr < size and 0 <= cc < size:
                    in_outer = (0 <= r <= 6 and (c in (0, 6))) or (0 <= c <= 6 and (r in (0, 6)))
                    in_inner = 2 <= r <= 4 and 2 <= c <= 4
                    set_mod(rr, cc, 1 if (in_outer or in_inner) else 0)

    place_finder(0, 0)
    place_finder(0, size - 7)
    place_finder(size - 7, 0)

    # أنماط المحاذاة
    for ar in aligns:
        for ac in aligns:
            if reserved[ar, ac]:
                continue
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    val = 1 if (max(abs(dr), abs(dc)) in (0, 2)) else 0
                    set_mod(ar + dr, ac + dc, val)

    # أنماط التوقيت
    for i in range(8, size - 8):
        val = 1 if i % 2 == 0 else 0
        if not reserved[6, i]:
            set_mod(6, i, val)
        if not reserved[i, 6]:
            set_mod(i, 6, val)

    # البكسل الداكن الثابت
    set_mod(size - 8, 8, 1)

    # حجز معلومات التنسيق
    for i in range(9):
        reserved[8, i] = True
        reserved[i, 8] = True
    for i in range(8):
        reserved[8, size - 1 - i] = True
        reserved[size - 1 - i, 8] = True

    # حجز معلومات الإصدار للإصدارات >= 7
    if chosen_v >= 7:
        vbits = _bch_version_bits(chosen_v)
        for i in range(18):
            bit = (vbits >> i) & 1
            r = i // 3
            c = size - 11 + (i % 3)
            set_mod(r, c, bit)
            set_mod(c, r, bit)

    # تعبئة البيانات بتعرج عمودي
    bi = 0
    up = True
    c = size - 1
    while c > 0:
        if c == 6:
            c -= 1
        rows = range(size - 1, -1, -1) if up else range(size)
        for r in rows:
            for dc in (0, -1):
                cc = c + dc
                if not reserved[r, cc]:
                    bit = bitstream[bi] if bi < len(bitstream) else 0
                    bi += 1
                    # قناع 0: (r + cc) % 2 == 0
                    if (r + cc) % 2 == 0:
                        bit ^= 1
                    mat[r, cc] = bit
        up = not up
        c -= 2

    # كتابة معلومات التنسيق وفق معيار ISO/IEC 18004 (EC=L -> 0b01, Mask=0)
    fmt = _bch_format_bits(0b01, 0)
    # النسخة الأولى حول نمط البحث العلوي الأيسر (من MSB=14 إلى LSB=0)
    tl_coords = [
        (8, 0), (8, 1), (8, 2), (8, 3), (8, 4), (8, 5), (8, 7), (8, 8),
        (7, 8), (5, 8), (4, 8), (3, 8), (2, 8), (1, 8), (0, 8),
    ]
    # النسخة الثانية: عمودي سفلي أيسر + أفقي علوي أيمن
    other_coords = [
        (size - 1, 8), (size - 2, 8), (size - 3, 8), (size - 4, 8),
        (size - 5, 8), (size - 6, 8), (size - 7, 8),
        (8, size - 8), (8, size - 7), (8, size - 6), (8, size - 5),
        (8, size - 4), (8, size - 3), (8, size - 2), (8, size - 1),
    ]
    for idx in range(15):
        bit = (fmt >> (14 - idx)) & 1
        r1, c1 = tl_coords[idx]
        r2, c2 = other_coords[idx]
        mat[r1, c1] = bit
        mat[r2, c2] = bit

    return mat


def generate_qr_image(payload: str, box_size: int = 8, border: int = 4) -> Image.Image:
    """إنشاء صورة QR Code ككائن Pillow Image."""
    if not isinstance(payload, str) or not payload.strip():
        raise ValueError("لا يمكن إنشاء رمز QR لنص فارغ.")

    if HAS_QRCODE_LIB:
        qr = qrcode.QRCode(
            version=None,
            error_correction=qrcode.constants.ERROR_CORRECT_M,
            box_size=box_size,
            border=border,
        )
        qr.add_data(payload)
        qr.make(fit=True)
        return qr.make_image(fill_color="black", back_color="white").convert("RGB")

    mat = _encode_qr_matrix_fallback(payload)
    n = mat.shape[0]
    padded = np.zeros((n + 2 * border, n + 2 * border), dtype=np.uint8)
    padded[border:border + n, border:border + n] = mat
    img_arr = np.where(padded == 1, 0, 255).astype(np.uint8)
    img_arr = np.repeat(np.repeat(img_arr, box_size, axis=0), box_size, axis=1)
    return Image.fromarray(img_arr, mode="L").convert("RGB")


def generate_qr_bytes(payload: str, box_size: int = 8, border: int = 4) -> bytes:
    """إنشاء رمز QR Code وإرجاعه كبايتات PNG."""
    img = generate_qr_image(payload, box_size=box_size, border=border)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def save_qr_code(payload: str, output_path: str | Path, box_size: int = 8, border: int = 4) -> Path:
    """حفظ صورة QR Code إلى المسار المحدد."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img = generate_qr_image(payload, box_size=box_size, border=border)
    img.save(out, format="PNG")
    return out


def decode_qr_from_image(image_input: Any) -> str:
    """
    قراءة نص QR Code من مسار ملف أو كائن PIL Image أو مصفوفة NumPy أو بايتات.
    يجرب pyzbar أولاً ثم OpenCV QRCodeDetector.
    """
    if isinstance(image_input, (str, Path)):
        pil_img = Image.open(image_input).convert("RGB")
    elif isinstance(image_input, (bytes, bytearray)):
        pil_img = Image.open(io.BytesIO(image_input)).convert("RGB")
    elif hasattr(image_input, "read"):
        data = image_input.read()
        if hasattr(image_input, "seek"):
            image_input.seek(0)
        pil_img = Image.open(io.BytesIO(data)).convert("RGB")
    elif isinstance(image_input, Image.Image):
        pil_img = image_input.convert("RGB")
    elif isinstance(image_input, np.ndarray):
        arr = image_input
        if arr.ndim == 2:
            pil_img = Image.fromarray(arr, mode="L").convert("RGB")
        else:
            pil_img = Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))
    else:
        raise ValueError("نوع مدخل غير مدعوم لقراءة رمز QR.")

    if HAS_PYZBAR:
        decoded = pyzbar_decode(pil_img)
        if decoded:
            text = decoded[0].data.decode("utf-8", errors="strict").strip()
            if text:
                return text

    np_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    detector = cv2.QRCodeDetector()
    text, _, _ = detector.detectAndDecode(np_bgr)
    if text and text.strip():
        return text.strip()

    # محاولة إضافية بتحويل إلى تدرج رمادي وتباين أوضح
    gray = cv2.cvtColor(np_bgr, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    text, _, _ = detector.detectAndDecode(thresh)
    if text and text.strip():
        return text.strip()

    raise ValueError("لم يتم العثور على رمز QR صالح داخل الصورة أو تعذّرت قراءته.")
