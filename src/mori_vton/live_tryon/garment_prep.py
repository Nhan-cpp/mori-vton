"""One-time flat-lay garment background removal, structural anchor detection, and 2D mesh prep.

Chạy đúng 1 lần khi người dùng chọn áo (hoặc đổi danh mục), sau đó lưu cache trong RAM để
vòng lặp camera live 30 FPS chỉ cần warp lưới tam giác dựng sẵn (0 ms chi phí tiền xử lý).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from PIL import Image, ImageOps

from ..image_io import has_alpha_channel


@dataclass
class PreparedGarment:
    """Pre-segmented RGBA flat-lay garment and its structured 2D anchor mesh."""

    rgba: np.ndarray  # (H, W, 4) uint8 in RGB+A order
    bgra: np.ndarray  # (H, W, 4) uint8 pre-converted for zero-copy OpenCV warping
    category: str  # "tops" | "bottoms" | "one-pieces"
    vertices: dict[str, tuple[float, float]]  # named anchor points in rgba pixel coordinates
    triangles: list[tuple[str, str, str]]  # pre-triangulated mesh using vertex names
    has_sleeves: bool
    sleeve_type: Literal["none", "short", "long"]
    torso_width_px: float
    torso_height_px: float
    mean_luminance: float


def extract_flatlay_rgba(
    image: Image.Image | str | Path,
    *,
    max_dim: int = 768,
    bg_lab_threshold: float = 16.0,
) -> np.ndarray:
    """Extract clean RGBA (H, W, 4 uint8) from a flat-lay garment image without punching out inner logos.

    - Nếu ảnh có kênh alpha thực sự (min alpha < 250): dùng trực tiếp alpha gốc + làm mượt biên nhẹ.
    - Nếu ảnh nền đơn sắc (trắng/xám studio): tính khoảng cách màu CIELAB so với viền ngoài và chỉ
      loại bỏ thành phần nền liên thông chạm mép ảnh (border flood-fill), bảo vệ 100% họa tiết/chữ trắng
      nằm bên trong áo.
    """
    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            opened.load()
            pil_src = ImageOps.exif_transpose(opened).copy()
    else:
        pil_src = ImageOps.exif_transpose(image)

    # Co gọn cạnh dài tối đa max_dim để tăng tốc warp mà vẫn giữ chữ/họa tiết sắc nét
    w0, h0 = pil_src.size
    if max(w0, h0) > max_dim:
        scale = max_dim / float(max(w0, h0))
        pil_src = pil_src.resize(
            (max(2, int(round(w0 * scale))), max(2, int(round(h0 * scale)))),
            Image.Resampling.LANCZOS,
        )

    if has_alpha_channel(pil_src):
        rgba = np.array(pil_src.convert("RGBA"), dtype=np.uint8)
        alpha = rgba[:, :, 3]
        if int(alpha.min()) < 245 and int(alpha.max()) > 10:
            return _crop_tight_rgba(rgba)

    rgb = np.array(pil_src.convert("RGB"), dtype=np.uint8)
    h, w = rgb.shape[:2]

    # Ước lượng màu nền trong không gian CIELAB từ dải viền 4px xung quanh ảnh
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    border = max(2, min(6, min(h, w) // 20))
    border_pixels = np.concatenate(
        [
            lab[:border, :, :].reshape(-1, 3),
            lab[-border:, :, :].reshape(-1, 3),
            lab[:, :border, :].reshape(-1, 3),
            lab[:, -border:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_median = np.median(border_pixels, axis=0)
    bg_mad = float(np.median(np.linalg.norm(border_pixels - bg_median, axis=1)))
    adaptive_thresh = max(bg_lab_threshold, min(32.0, bg_mad * 2.5 + 10.0))

    dist = np.linalg.norm(lab - bg_median[None, None, :], axis=2)
    bg_candidate = (dist < adaptive_thresh).astype(np.uint8)

    # Chỉ coi là nền những vùng bg_candidate liên thông chạm 4 cạnh ảnh (bảo vệ chữ/logo trắng bên trong!)
    num_labels, labels = cv2.connectedComponents(bg_candidate, connectivity=4)
    border_labels = set(np.unique(labels[0, :]).tolist())
    border_labels.update(np.unique(labels[-1, :]).tolist())
    border_labels.update(np.unique(labels[:, 0]).tolist())
    border_labels.update(np.unique(labels[:, -1]).tolist())
    border_labels.discard(0)

    is_bg = np.isin(labels, list(border_labels)) if border_labels else np.zeros((h, w), dtype=bool)
    fg_mask = (~is_bg).astype(np.uint8) * 255

    # Giữ thành phần tiền cảnh chính (bỏ nhiễu đốm nhỏ ngoài nền)
    n_fg, fg_labels, stats, _ = cv2.connectedComponentsWithStats(fg_mask, connectivity=8)
    if n_fg > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        max_area = int(areas.max())
        keep = np.zeros_like(fg_mask)
        for comp_idx in range(1, n_fg):
            if stats[comp_idx, cv2.CC_STAT_AREA] >= max(64, int(max_area * 0.05)):
                keep[fg_labels == comp_idx] = 255
        fg_mask = keep

    # Khép lỗ nhỏ & loại bỏ viền trắng mảnh (halo) quanh áo tối màu, sau đó feather nhẹ vùng biên
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, k3, iterations=1)
    eroded = cv2.erode(fg_mask, k3, iterations=1)
    soft_edge = cv2.GaussianBlur(eroded, (5, 5), sigmaX=1.1)
    # Giữ vùng lõi hoàn toàn đục (255), chỉ làm mượt dải viền ngoài
    inner_core = cv2.erode(eroded, k3, iterations=2)
    alpha = np.where(inner_core > 0, 255, soft_edge).astype(np.uint8)

    # Phòng hờ trường hợp ảnh có nền quá phức tạp khiến mask rỗng
    if int((alpha > 20).sum()) < max(100, int(h * w * 0.02)):
        alpha = np.full((h, w), 255, dtype=np.uint8)

    rgba = np.dstack([rgb, alpha])
    return _crop_tight_rgba(rgba)


def _crop_tight_rgba(rgba: np.ndarray, margin: int = 2) -> np.ndarray:
    h, w = rgba.shape[:2]
    ys, xs = np.where(rgba[:, :, 3] > 20)
    if len(xs) == 0 or len(ys) == 0:
        return rgba
    x0 = max(0, int(xs.min()) - margin)
    y0 = max(0, int(ys.min()) - margin)
    x1 = min(w, int(xs.max()) + margin + 1)
    y1 = min(h, int(ys.max()) + margin + 1)
    return np.ascontiguousarray(rgba[y0:y1, x0:x1])


def _central_run_bounds(mask_row: np.ndarray, center_x: int) -> tuple[int, int] | None:
    """Return (left, right) of the contiguous foreground run containing or closest to center_x."""
    w = len(mask_row)
    fg = np.where(mask_row > 127)[0]
    if len(fg) == 0:
        return None
    # Tách thành các đoạn liên tục
    splits = np.where(np.diff(fg) > 1)[0] + 1
    runs = np.split(fg, splits)
    # Ưu tiên đoạn chứa center_x
    for run in runs:
        if run[0] <= center_x <= run[-1]:
            return int(run[0]), int(run[-1])
    # Nếu tâm bị hở (ví dụ cổ áo khoét sâu hoặc ống quần), chọn đoạn gần center_x nhất
    best = min(runs, key=lambda r: min(abs(int(r[0]) - center_x), abs(int(r[-1]) - center_x)))
    return int(best[0]), int(best[-1])


def _row_runs(mask_row: np.ndarray) -> list[tuple[int, int]]:
    fg = np.where(mask_row > 127)[0]
    if len(fg) == 0:
        return []
    splits = np.where(np.diff(fg) > 1)[0] + 1
    return [(int(r[0]), int(r[-1])) for r in np.split(fg, splits)]


def _is_sleeveless_full_span(mask: np.ndarray, category: str) -> bool:
    """A flat-lay whose torso fills the crop width is sleeveless when it only reaches full width
    below the armhole (tank top), not right under the shoulder seam (sleeves sewn on the shoulder)."""
    ys = np.where(mask.max(axis=1) > 127)[0]
    if len(ys) < 16:
        return False
    top, bottom = int(ys[0]), int(ys[-1])
    height = bottom - top + 1
    widths = []
    for y in range(top, bottom + 1):
        xs = np.where(mask[y] > 127)[0]
        widths.append(float(xs[-1] - xs[0] + 1) if len(xs) else 0.0)
    widths_a = np.asarray(widths)
    mid = widths_a[int(0.40 * height) : max(int(0.40 * height) + 1, int(0.60 * height))]
    full_w = float(np.median(mid)) if len(mid) else float(widths_a.max())
    reach = np.where(widths_a >= 0.95 * full_w)[0]
    if len(reach) == 0:
        return False
    depth_thr = 0.13 if category == "one-pieces" else 0.18
    return (float(reach[0]) / height) > depth_thr


def _separated_sleeve_bottoms(mask: np.ndarray, center_x: int, y0: int, y1: int) -> tuple[float, float] | None:
    """Lowest row of a sleeve run separated from the torso run, per side; None if sleeves touch the body."""
    h = mask.shape[0]
    bottoms = [-1.0, -1.0]
    for y in range(max(0, y0), min(h, y1)):
        runs = _row_runs(mask[y])
        if len(runs) < 2:
            continue
        central = next((r for r in runs if r[0] <= center_x <= r[1]), None)
        if central is None:
            central = min(runs, key=lambda r: min(abs(r[0] - center_x), abs(r[1] - center_x)))
        for r in runs:
            if r == central:
                continue
            side = 0 if r[1] < central[0] else 1
            bottoms[side] = float(y)
    if bottoms[0] < 0 or bottoms[1] < 0:
        return None
    return bottoms[0], bottoms[1]


def _top_fg_y(mask: np.ndarray, x: int, default_y: float) -> float:
    h, w = mask.shape
    cx = max(0, min(w - 1, int(round(x))))
    x0 = max(0, cx - 3)
    x1 = min(w, cx + 4)
    ys = np.where(mask[:, x0:x1].max(axis=1) > 127)[0]
    return float(ys[0]) if len(ys) > 0 else float(default_y)


def _build_top_mesh(
    rgba: np.ndarray,
    *,
    category: str,
) -> tuple[dict[str, tuple[float, float]], list[tuple[str, str, str]], bool, Literal["none", "short", "long"], float, float]:
    h, w = rgba.shape[:2]
    mask = rgba[:, :, 3]
    cx = w // 2

    # 1. Tìm bề rộng thân áo (torso) từ đoạn liên tục ở giữa trong vùng eo [46%..82% H]
    #    (tự tách biệt thân áo với 2 tay áo dài thõng hai bên nếu có khe hở nền).
    torso_lefts: list[int] = []
    torso_rights: list[int] = []
    y_start = int(h * (0.44 if category == "one-pieces" else 0.46))
    y_end = int(h * (0.76 if category == "one-pieces" else 0.82))
    for y in range(y_start, max(y_start + 1, y_end)):
        bounds = _central_run_bounds(mask[y], cx)
        if bounds is not None:
            torso_lefts.append(bounds[0])
            torso_rights.append(bounds[1])

    if torso_lefts:
        tx_l = float(np.percentile(torso_lefts, 35))
        tx_r = float(np.percentile(torso_rights, 65))
    else:
        tx_l, tx_r = w * 0.22, w * 0.78

    # Nếu ống tay dính sát thân (không có khe hở), kẹp tỉ lệ thân hợp lý.
    # Áo không tay (ba lỗ) trải phẳng cũng phủ kín bề ngang ảnh nhưng chỉ đạt bề rộng tối đa dưới vòng
    # nách; V1 kẹp cả trường hợp này nên coi phần thân hai bên là "tay áo dài" (lỗi LiveBench phát hiện).
    if (tx_r - tx_l) > w * 0.88 and not _is_sleeveless_full_span(mask, category):
        tx_l = max(tx_l, w * 0.16)
        tx_r = min(tx_r, w * 0.84)

    tx_c = 0.5 * (tx_l + tx_r)
    torso_w = max(8.0, tx_r - tx_l)

    # 2. Tìm cổ áo, hai đỉnh vai-cổ (collar_l/r), vai trái/phải, nách, eo, gấu áo
    collar_y = _top_fg_y(mask, int(round(tx_c)), h * 0.08)
    collar_y = min(collar_y, h * 0.26)

    col_l_x = tx_l + torso_w * 0.24
    col_r_x = tx_r - torso_w * 0.24
    col_l_y = _top_fg_y(mask, int(round(col_l_x)), 0.0)
    col_r_y = _top_fg_y(mask, int(round(col_r_x)), 0.0)

    sh_l_y = _top_fg_y(mask, int(round(tx_l)), h * 0.06)
    sh_r_y = _top_fg_y(mask, int(round(tx_r)), h * 0.06)
    sh_y = min(col_l_y, col_r_y, sh_l_y, sh_r_y, h * 0.22)

    # Nách: nơi tay áo nối thân (khoảng 30-38% chiều cao với áo, 24-30% với đầm liền)
    armpit_frac = 0.25 if category == "one-pieces" else 0.35
    armpit_y = max(collar_y + 8.0, h * armpit_frac)
    waist_y = h * (0.58 if category == "one-pieces" else 0.66)

    # Gấu áo: lấy theo phần trăm cao của cột thân giữa để tránh bị méo bởi 1-2 px lồi ở chính giữa
    torso_col_l = max(0, int(round(tx_l + torso_w * 0.10)))
    torso_col_r = min(w, max(torso_col_l + 2, int(round(tx_r - torso_w * 0.10))))
    col_bottoms: list[int] = []
    for x_col in range(torso_col_l, torso_col_r, max(1, (torso_col_r - torso_col_l) // 16)):
        ys = np.where(mask[:, x_col] > 127)[0]
        if len(ys) > 0:
            col_bottoms.append(int(ys[-1]))
    hem_y = float(np.percentile(col_bottoms, 85)) if col_bottoms else float(h - 1)

    # Đo độ rộng gấu áo ở mức hem_y - 5% chiều cao (chặn không cho nhảy sang ống tay áo chạm thân)
    hem_probe_y = max(int(waist_y) + 2, min(h - 1, int(round(hem_y - max(6.0, h * 0.05)))))
    hem_bounds = _central_run_bounds(mask[hem_probe_y], int(round(tx_c)))
    max_flare = torso_w * 0.12
    if hem_bounds is not None and (hem_bounds[1] - hem_bounds[0]) >= torso_w * 0.65:
        hem_l = max(tx_l - max_flare, float(hem_bounds[0]))
        hem_r = min(tx_r + max_flare, float(hem_bounds[1]))
    else:
        hem_l, hem_r = tx_l, tx_r

    # Đo độ rộng eo thực tại waist_y (giữ trong biên thân áo nếu tay dài chạm vào eo)
    waist_bounds = _central_run_bounds(mask[min(h - 1, int(round(waist_y)))], int(round(tx_c)))
    if waist_bounds is not None and (waist_bounds[1] - waist_bounds[0]) >= torso_w * 0.60:
        waist_l = max(tx_l - max_flare * 0.5, float(waist_bounds[0]))
        waist_r = min(tx_r + max_flare * 0.5, float(waist_bounds[1]))
    else:
        waist_l, waist_r = 0.5 * (tx_l + hem_l), 0.5 * (tx_r + hem_r)

    # 3. Phát hiện tay áo ở vùng nửa trên [0..48% H] bên ngoài [tx_l, tx_r]
    #    (tránh nhầm góc gấu áo hơi loe ở đáy áo thun thành tay áo dài!)
    sleeve_l_bound = max(1, int(round(tx_l)))
    sleeve_r_bound = min(w - 1, int(round(tx_r)))
    upper_h = max(4, int(round(h * 0.48)))
    lower_y = int(round(h * 0.58))

    left_upper = mask[:upper_h, :sleeve_l_bound] > 127
    right_upper = mask[:upper_h, sleeve_r_bound:] > 127
    l_ext = (tx_l - float(np.where(left_upper)[1].min())) if left_upper.any() else 0.0
    r_ext = float(np.where(right_upper)[1].max()) if right_upper.any() else 0.0
    has_sleeves = (l_ext > torso_w * 0.10) and (r_ext > torso_w * 0.10)

    vertices: dict[str, tuple[float, float]] = {
        "sh_l": (tx_l, sh_l_y),
        "collar_l": (col_l_x, col_l_y),
        "neck": (tx_c, collar_y),
        "collar_r": (col_r_x, col_r_y),
        "sh_r": (tx_r, sh_r_y),
        "armpit_l": (tx_l, armpit_y),
        "chest_c": (tx_c, armpit_y),
        "armpit_r": (tx_r, armpit_y),
        "waist_l": (waist_l, waist_y),
        "waist_c": (tx_c, waist_y),
        "waist_r": (waist_r, waist_y),
        "hem_l": (hem_l, hem_y),
        "hem_c": (tx_c, hem_y),
        "hem_r": (hem_r, hem_y),
    }

    triangles: list[tuple[str, str, str]] = [
        ("sh_l", "collar_l", "armpit_l"),
        ("collar_l", "neck", "armpit_l"),
        ("neck", "chest_c", "armpit_l"),
        ("neck", "collar_r", "chest_c"),
        ("collar_r", "armpit_r", "chest_c"),
        ("collar_r", "sh_r", "armpit_r"),
        ("armpit_l", "chest_c", "waist_l"),
        ("chest_c", "waist_c", "waist_l"),
        ("chest_c", "armpit_r", "waist_c"),
        ("armpit_r", "waist_r", "waist_c"),
        ("waist_l", "waist_c", "hem_l"),
        ("waist_c", "hem_c", "hem_l"),
        ("waist_c", "waist_r", "hem_c"),
        ("waist_r", "hem_r", "hem_c"),
    ]

    sleeve_type: Literal["none", "short", "long"] = "none"
    if has_sleeves:
        # Phân biệt tay ngắn vs tay dài: chỉ coi là tay dài khi vùng nửa dưới bên ngoài [hem_l, hem_r]
        # có diện tích lớn đáng kể (>= 25% diện tích tay nửa trên), loại bỏ hoàn toàn phần gấu áo hơi loe!
        lower_l_lim = max(1, int(round(min(tx_l, hem_l) - 2)))
        lower_r_lim = min(w - 1, int(round(max(tx_r, hem_r) + 2)))
        left_lower = mask[lower_y:, :lower_l_lim] > 127
        right_lower = mask[lower_y:, lower_r_lim:] > 127
        upper_area = max(1, int(left_upper.sum()) + int(right_upper.sum()))
        lower_area = int(left_lower.sum()) + int(right_lower.sum())
        sleeve_type = "long" if (lower_area / float(upper_area)) >= 0.25 else "short"
        # Khi tay áo tách khỏi thân (có khe nền), đo trực tiếp điểm thấp nhất của ống tay so với eo:
        # đúng cho cả đầm dài (V1 đo theo 58% chiều cao cả đầm nên nhận nhầm tay dài thành tay ngắn).
        sep = _separated_sleeve_bottoms(mask, int(round(tx_c)), int(round(armpit_y)), int(round(hem_y)))
        if sep is not None:
            sleeve_type = "long" if min(sep) >= waist_y - 0.04 * h else "short"

        if sleeve_type == "long":
            ly_all, lx_all = np.where(mask[:, :lower_l_lim] > 127)
            ry_all, rx_rel = np.where(mask[:, lower_r_lim:] > 127)
            rx_all = rx_rel + lower_r_lim
            l_max_y = float(np.percentile(ly_all, 98)) if len(ly_all) else hem_y
            r_max_y = float(np.percentile(ry_all, 98)) if len(ry_all) else hem_y
            l_mid_y = 0.5 * (armpit_y + l_max_y)
            r_mid_y = 0.5 * (armpit_y + r_max_y)

            def _band_lr(xs_arr, ys_arr, target_y, fallback_out, fallback_in):
                sel = xs_arr[np.abs(ys_arr - target_y) <= max(6.0, h * 0.04)]
                if len(sel) >= 4:
                    return float(np.percentile(sel, 5)), float(np.percentile(sel, 95))
                return fallback_out, fallback_in

            l_el_out, l_el_in = _band_lr(lx_all, ly_all, l_mid_y, max(0.0, tx_l - l_ext), tx_l - 2.0)
            l_cu_out, l_cu_in = _band_lr(lx_all, ly_all, l_max_y - 4.0, l_el_out, l_el_in)
            r_el_in, r_el_out = _band_lr(rx_all, ry_all, r_mid_y, tx_r + 2.0, min(float(w - 1), tx_r + r_ext))
            r_cu_in, r_cu_out = _band_lr(rx_all, ry_all, r_max_y - 4.0, r_el_in, r_el_out)

            # Thêm đốt khuỷu tay để tay dài gập tự nhiên theo cánh tay người!
            vertices["sl_l_el_out"] = (l_el_out, l_mid_y)
            vertices["sl_l_el_in"] = (l_el_in, l_mid_y)
            vertices["sl_l_out"] = (l_cu_out, l_max_y)
            vertices["sl_l_in"] = (l_cu_in, l_max_y)

            vertices["sl_r_el_out"] = (r_el_out, r_mid_y)
            vertices["sl_r_el_in"] = (r_el_in, r_mid_y)
            vertices["sl_r_out"] = (r_cu_out, r_max_y)
            vertices["sl_r_in"] = (r_cu_in, r_max_y)

            triangles.extend(
                [
                    ("sh_l", "armpit_l", "sl_l_el_out"),
                    ("armpit_l", "sl_l_el_in", "sl_l_el_out"),
                    ("sl_l_el_out", "sl_l_el_in", "sl_l_out"),
                    ("sl_l_el_in", "sl_l_in", "sl_l_out"),
                    ("sh_r", "sl_r_el_out", "armpit_r"),
                    ("armpit_r", "sl_r_el_out", "sl_r_el_in"),
                    ("sl_r_el_out", "sl_r_out", "sl_r_el_in"),
                    ("sl_r_el_in", "sl_r_out", "sl_r_in"),
                ]
            )
        else:
            # Tay ngắn: chỉ đo trong vùng nửa trên [0..48% H]
            ly_u, lx_u = np.where(left_upper)
            ry_u, rx_u_rel = np.where(right_upper)
            rx_u = rx_u_rel + sleeve_r_bound

            l_outer_x = float(np.percentile(lx_u, 2))
            l_near = ly_u[lx_u <= l_outer_x + max(6.0, l_ext * 0.30)]
            l_top_y = float(np.percentile(l_near, 10)) if len(l_near) else sh_l_y
            l_bot_y = float(np.percentile(ly_u, 96))
            # Điểm đỉnh vai ngoài của tay ngắn (tránh cắt góc bo tròn của tay áo thun!)
            l_cap_x = 0.5 * (tx_l + l_outer_x)
            l_cap_y = _top_fg_y(mask[:upper_h, :], int(round(l_cap_x)), sh_l_y)

            r_outer_x = float(np.percentile(rx_u, 98))
            r_near = ry_u[rx_u >= r_outer_x - max(6.0, r_ext * 0.30)]
            r_top_y = float(np.percentile(r_near, 10)) if len(r_near) else sh_r_y
            r_bot_y = float(np.percentile(ry_u, 96))
            r_cap_x = 0.5 * (tx_r + r_outer_x)
            r_cap_y = _top_fg_y(mask[:upper_h, :], int(round(r_cap_x)), sh_r_y)

            vertices["sl_l_cap"] = (l_cap_x, l_cap_y)
            vertices["sl_l_out"] = (l_outer_x, l_top_y)
            vertices["sl_l_in"] = (l_outer_x + l_ext * 0.35, max(l_bot_y, l_top_y + 10.0))

            vertices["sl_r_cap"] = (r_cap_x, r_cap_y)
            vertices["sl_r_out"] = (r_outer_x, r_top_y)
            vertices["sl_r_in"] = (r_outer_x - r_ext * 0.35, max(r_bot_y, r_top_y + 10.0))

            triangles.extend(
                [
                    ("sh_l", "sl_l_cap", "armpit_l"),
                    ("sl_l_cap", "sl_l_out", "armpit_l"),
                    ("armpit_l", "sl_l_out", "sl_l_in"),
                    ("sh_r", "armpit_r", "sl_r_cap"),
                    ("sl_r_cap", "armpit_r", "sl_r_out"),
                    ("armpit_r", "sl_r_in", "sl_r_out"),
                ]
            )

    torso_h = max(8.0, hem_y - sh_y)
    return vertices, triangles, has_sleeves, sleeve_type, torso_w, torso_h


def _build_bottoms_mesh(
    rgba: np.ndarray,
) -> tuple[dict[str, tuple[float, float]], list[tuple[str, str, str]], float, float]:
    h, w = rgba.shape[:2]
    mask = rgba[:, :, 3]
    cx = w * 0.5

    top_ys = np.where(mask.max(axis=1) > 127)[0]
    y_top = float(top_ys[0]) if len(top_ys) else 0.0
    y_bot = float(top_ys[-1]) if len(top_ys) else float(h - 1)
    y_mid = y_top + (y_bot - y_top) * 0.35
    y_knee = y_top + (y_bot - y_top) * 0.68

    def _row_span(y: float) -> tuple[float, float]:
        yi = max(0, min(h - 1, int(round(y))))
        xs = np.where(mask[yi] > 127)[0]
        if len(xs) == 0:
            return w * 0.1, w * 0.9
        return float(xs[0]), float(xs[-1])

    wl, wr = _row_span(y_top + (y_bot - y_top) * 0.06)
    hl, hr = _row_span(y_mid)
    kl, kr = _row_span(y_knee)
    al, ar = _row_span(y_bot - 4.0)

    vertices = {
        "hip_l": (wl, y_top),
        "hip_c": (cx, y_top),
        "hip_r": (wr, y_top),
        "thigh_l": (hl, y_mid),
        "crotch": (cx, y_mid),
        "thigh_r": (hr, y_mid),
        "knee_l": (kl, y_knee),
        "knee_c": (cx, y_knee),
        "knee_r": (kr, y_knee),
        "ankle_l": (al, y_bot),
        "ankle_c": (cx, y_bot),
        "ankle_r": (ar, y_bot),
    }
    triangles = [
        ("hip_l", "hip_c", "thigh_l"),
        ("hip_c", "crotch", "thigh_l"),
        ("hip_c", "hip_r", "crotch"),
        ("hip_r", "thigh_r", "crotch"),
        ("thigh_l", "crotch", "knee_l"),
        ("crotch", "knee_c", "knee_l"),
        ("crotch", "thigh_r", "knee_c"),
        ("thigh_r", "knee_r", "knee_c"),
        ("knee_l", "knee_c", "ankle_l"),
        ("knee_c", "ankle_c", "ankle_l"),
        ("knee_c", "knee_r", "ankle_c"),
        ("knee_r", "ankle_r", "ankle_c"),
    ]
    return vertices, triangles, max(8.0, wr - wl), max(8.0, y_bot - y_top)


def prepare_flatlay_garment(
    image: Image.Image | str | Path,
    *,
    category: str = "tops",
    max_dim: int = 768,
) -> PreparedGarment:
    """Segment a 2D flat-lay garment once and precompute its anatomical mesh."""
    if category not in ("tops", "bottoms", "one-pieces"):
        raise ValueError(f"Danh mục áo không hợp lệ: {category!r}")

    rgba = extract_flatlay_rgba(image, max_dim=max_dim)
    fg_rgb = rgba[:, :, :3][rgba[:, :, 3] > 127]
    if len(fg_rgb) > 0:
        lum = float(
            (0.299 * fg_rgb[:, 0] + 0.587 * fg_rgb[:, 1] + 0.114 * fg_rgb[:, 2]).mean()
        )
    else:
        lum = 128.0

    if category == "bottoms":
        vertices, triangles, torso_w, torso_h = _build_bottoms_mesh(rgba)
        has_sleeves = False
        sleeve_type: Literal["none", "short", "long"] = "none"
    else:
        vertices, triangles, has_sleeves, sleeve_type, torso_w, torso_h = _build_top_mesh(
            rgba, category=category
        )

    bgra = np.ascontiguousarray(cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
    return PreparedGarment(
        rgba=rgba,
        bgra=bgra,
        category=category,
        vertices=vertices,
        triangles=triangles,
        has_sleeves=has_sleeves,
        sleeve_type=sleeve_type,
        torso_width_px=torso_w,
        torso_height_px=torso_h,
        mean_luminance=lum,
    )
