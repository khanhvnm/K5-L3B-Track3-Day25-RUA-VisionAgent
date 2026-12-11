"""Hình học box & thống kê. Hệ chuẩn duy nhất: [xmin, ymin, xmax, ymax] trong 0–1000."""
from __future__ import annotations

import math

from .constants import ABSTAIN_REASONS, BOX_AREA_MAX, BOX_AREA_MIN, DECISIONS


def iou(box_a, box_b) -> float:
    """IoU của 2 box [xmin, ymin, xmax, ymax] (cùng hệ toạ độ).

    - Trả 0.0 nếu một trong hai box là None / rỗng / suy biến (diện tích 0).
    - Kết quả nằm trong [0, 1].
    """
    if not box_a or not box_b or len(box_a) != 4 or len(box_b) != 4:
        return 0.0
    ax1, ay1, ax2, ay2 = (float(v) for v in box_a)
    bx1, by1, bx2, by2 = (float(v) for v in box_b)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    if area_a <= 0.0 or area_b <= 0.0:
        return 0.0
    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def box_area_ratio(box) -> float:
    """Tỉ lệ diện tích box (0–1000) so với toàn ảnh."""
    x1, y1, x2, y2 = map(float, box)
    return max(0.0, x2 - x1) * max(0.0, y2 - y1) / 1_000_000.0


def box_errors(box) -> list[str]:
    """Danh sách lỗi của một box chuẩn 0–1000 (rỗng = hợp lệ).

    Quy tắc (theo đề, Bước 5 – quy tắc 2):
      * đúng 4 số (int/float, không phải bool, không NaN)
      * 0 <= xmin < xmax <= 1000 và 0 <= ymin < ymax <= 1000
      * BOX_AREA_MIN < area_ratio < BOX_AREA_MAX
    """
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return ["box must be a 4-element list/tuple"]
    for v in box:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or math.isnan(v) or math.isinf(v):
            return ["box coordinates must be finite numbers (not bool/NaN/inf)"]

    xmin, ymin, xmax, ymax = (float(v) for v in box)
    errs: list[str] = []
    if not (0.0 <= xmin < xmax <= 1000.0):
        errs.append("x coordinates must satisfy 0 <= xmin < xmax <= 1000")
    if not (0.0 <= ymin < ymax <= 1000.0):
        errs.append("y coordinates must satisfy 0 <= ymin < ymax <= 1000")

    if not errs:
        area = box_area_ratio((xmin, ymin, xmax, ymax))
        if not (BOX_AREA_MIN < area < BOX_AREA_MAX):
            errs.append(f"box area ratio {area:.6f} must be in ({BOX_AREA_MIN}, {BOX_AREA_MAX})")
    return errs


def prediction_errors(pred: dict) -> list[str]:
    """Kiểm tra schema + nhất quán abstain/box của 1 dòng prediction (rỗng = hợp lệ).

    Quy tắc 1: abstain == True  -> decision == "ABSTAIN", abstain_reason ∈ ABSTAIN_REASONS,
                                   box_norm1000 là None hoặc [].
    Quy tắc 2: abstain == False -> decision ∈ {APPROVE, REJECT}, abstain_reason là None,
                                   box_norm1000 hợp lệ theo box_errors().
    Cũng yêu cầu: image_id (str), category (str), latency_ms > 0, model_name (str).
    """
    if not isinstance(pred, dict):
        return ["prediction must be a dict"]

    errs: list[str] = []
    for key in ("image_id", "category", "model_name"):
        val = pred.get(key)
        if not isinstance(val, str) or not val:
            errs.append(f"{key} must be a non-empty str")

    lat = pred.get("latency_ms")
    if isinstance(lat, bool) or not isinstance(lat, (int, float)) or math.isnan(lat) or math.isinf(lat) or lat <= 0:
        errs.append("latency_ms must be > 0")

    abstain = pred.get("abstain")
    if not isinstance(abstain, bool):
        errs.append("abstain must be a bool")
        return errs

    decision = pred.get("decision")
    reason = pred.get("abstain_reason")
    box = pred.get("box_norm1000")

    if abstain:
        if decision != "ABSTAIN":
            errs.append("abstain=True requires decision=='ABSTAIN'")
        if reason not in ABSTAIN_REASONS:
            errs.append(f"abstain=True requires abstain_reason in {ABSTAIN_REASONS}")
        if box is not None and box != []:
            errs.append("abstain=True requires box_norm1000 to be None or []")
    else:
        if decision not in ("APPROVE", "REJECT") or decision not in DECISIONS:
            errs.append("abstain=False requires decision in ('APPROVE', 'REJECT')")
        if reason is not None:
            errs.append("abstain=False requires abstain_reason to be None")
        errs.extend(box_errors(box))

    return errs


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Khoảng tin cậy Wilson score cho tỉ lệ k/n. n == 0 -> (0.0, 1.0)."""
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))
