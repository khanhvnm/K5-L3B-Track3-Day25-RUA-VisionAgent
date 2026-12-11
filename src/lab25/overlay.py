"""Bước 6 — Visual overlay: Gold box (xanh lá) + Predicted box (đỏ)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

GOLD_COLOR = (0, 200, 0)
PRED_COLOR = (230, 0, 0)


def _load_font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def norm1000_to_pixels(box, img_w: int, img_h: int) -> list[int]:
    """[xmin, ymin, xmax, ymax] 0–1000 -> pixel của ảnh kích thước (img_w, img_h)."""
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        raise ValueError(f"box must have 4 coordinates, got {box!r}")
    x1 = max(0, min(img_w, int(round(float(box[0]) / 1000.0 * img_w))))
    y1 = max(0, min(img_h, int(round(float(box[1]) / 1000.0 * img_h))))
    x2 = max(0, min(img_w, int(round(float(box[2]) / 1000.0 * img_w))))
    y2 = max(0, min(img_h, int(round(float(box[3]) / 1000.0 * img_h))))
    x1, x2 = min(x1, x2), max(x1, x2)
    y1, y2 = min(y1, y2), max(y1, y2)
    return [x1, y1, x2, y2]


def _draw_box_with_label(draw: ImageDraw.ImageDraw, box, img_w: int, img_h: int,
                         color: tuple[int, int, int], label: str, stroke: int, font) -> None:
    if not box:
        return
    x1, y1, x2, y2 = norm1000_to_pixels(box, img_w, img_h)
    rx1 = max(0, min(x1, img_w - 1))
    ry1 = max(0, min(y1, img_h - 1))
    rx2 = max(rx1 + 1, min(x2, img_w - 1)) if img_w > 1 else rx1
    ry2 = max(ry1 + 1, min(y2, img_h - 1)) if img_h > 1 else ry1
    draw.rectangle([rx1, ry1, rx2, ry2], outline=color, width=stroke)

    tb = draw.textbbox((0, 0), label, font=font)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    pad_x, pad_y = 4, 2
    tag_w = tw + 2 * pad_x
    tag_h = th + 2 * pad_y
    ty1 = ry1 - tag_h if ry1 >= tag_h else ry1
    tx1 = min(rx1, max(0, img_w - tag_w))
    draw.rectangle([tx1, ty1, min(img_w - 1, tx1 + tag_w), min(img_h - 1, ty1 + tag_h)], fill=color)
    draw.text((tx1 + pad_x, ty1 + pad_y - tb[1]), label, fill=(255, 255, 255), font=font)


def draw_overlay(image_path, gold_box, pred_box, out_path, caption: str = "") -> Path:
    """Vẽ gold (xanh lá) và pred (đỏ) lên ảnh gốc, lưu PNG vào out_path.

    - gold_box / pred_box: box 0–1000 hoặc None (bỏ qua box None).
    - Độ dày nét tỉ lệ với kích thước ảnh (≥ 3 px), có nhãn "GOLD"/"PRED".
    - caption (tuỳ chọn) in ở góc trên trái trên nền đen.
    """
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(image_path) as src:
        im = ImageOps.exif_transpose(src).convert("RGB")

    img_w, img_h = im.size
    draw = ImageDraw.Draw(im)
    stroke = max(3, int(round(min(img_w, img_h) * 0.006)))
    font = _load_font(max(12, min(img_w, img_h) // 28))

    _draw_box_with_label(draw, gold_box, img_w, img_h, GOLD_COLOR, "GOLD", stroke, font)
    _draw_box_with_label(draw, pred_box, img_w, img_h, PRED_COLOR, "PRED", stroke, font)

    if caption:
        tb = draw.textbbox((0, 0), caption, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        pad_x, pad_y = 6, 3
        draw.rectangle(
            [0, 0, min(img_w - 1, tw + 2 * pad_x), min(img_h - 1, th + 2 * pad_y)],
            fill=(0, 0, 0),
        )
        draw.text((pad_x, pad_y - tb[1]), caption, fill=(255, 255, 255), font=font)

    im.save(out, format="PNG")
    return out
