"""Automatic 2D Flat-Lay -> 3D UV Texture Atlas mapper for `GarmentMesh3D`.

Chạy đúng 1 lần khi chọn ảnh áo `flat-lay`:
- Tái sử dụng thuật toán tách nền thông minh (`extract_flatlay_rgba`, bảo toàn chữ/logo trắng).
- Trích màu vải chủ đạo để lấp đầy mặt sau & mặt trong cổ áo (tạo chiều sâu 3D tự nhiên,
  không bao giờ bị in ngược logo ra sau lưng hay viền trắng ở đường nối UV).
- Đóng gói tất cả vào 1 UV Atlas RGBA duy nhất (`768×768`):
    • Thân áo trước: u in [0.00..0.55], v in [0.00..1.00]
    • Tay áo trái:  u in [0.56..0.77], v in [0.00..0.50]
    • Tay áo phải:  u in [0.78..1.00], v in [0.00..0.50]
    • Vải mặt sau:  u in [0.56..1.00], v in [0.52..1.00]
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .garment_mesh import GarmentMesh3D, build_bottoms_garment_mesh_3d, build_top_garment_mesh_3d
from .garment_prep import prepare_flatlay_garment


@dataclass
class PreparedGarment3D:
    """Complete 3D garment asset ready for single-draw-call ModernGL GPU rendering."""

    mesh: GarmentMesh3D
    atlas_rgba: np.ndarray  # (H, W, 4) uint8 RGBA texture atlas
    dominant_rgb: tuple[int, int, int]
    mean_luminance: float
    category: str
    sleeve_type: str
    chest_depth: float


def _estimate_dominant_fabric_rgb(rgba: np.ndarray) -> tuple[int, int, int]:
    """Estimate dominant cotton/fabric RGB ignoring logos & high-contrast edges."""
    alpha = rgba[:, :, 3]
    h, w = alpha.shape
    # Lấy mẫu vùng thân dưới/giữa (ít dính chữ logo ở ngực trên)
    sub_rgb = rgba[int(h * 0.42) : int(h * 0.88), int(w * 0.25) : int(w * 0.75), :3]
    sub_a = alpha[int(h * 0.42) : int(h * 0.88), int(w * 0.25) : int(w * 0.75)]
    valid = sub_rgb[sub_a > 200]
    if len(valid) < 50:
        valid = rgba[:, :, :3][alpha > 180]
    if len(valid) == 0:
        return (40, 44, 52)
    med = np.median(valid, axis=0)
    return (int(med[0]), int(med[1]), int(med[2]))


def _fill_solid_rgb_bleed(rgba_patch: np.ndarray, fill_rgb: tuple[int, int, int]) -> np.ndarray:
    """Replace RGB of semi-transparent edge/background pixels with dominant fabric color to prevent white UV fringes."""
    out = rgba_patch.copy()
    low_a = out[:, :, 3] < 210
    out[low_a, 0] = fill_rgb[0]
    out[low_a, 1] = fill_rgb[1]
    out[low_a, 2] = fill_rgb[2]
    return out


def build_uv_texture_atlas(
    image: Image.Image | str | Path,
    *,
    category: str = "tops",
    chest_depth: float = 1.0,
    atlas_size: int = 768,
) -> PreparedGarment3D:
    """Segment a 2D flat-lay garment and pack its Front/Sleeves/Back into a single 3D UV Atlas."""
    prep2d = prepare_flatlay_garment(image, category=category, max_dim=768)
    src_rgba = prep2d.rgba
    sh, sw = src_rgba.shape[:2]
    dom_rgb = _estimate_dominant_fabric_rgb(src_rgba)

    atlas = np.zeros((atlas_size, atlas_size, 4), dtype=np.uint8)
    # Khởi tạo toàn bộ RGB bằng màu vải chủ đạo (chống viền trắng bilinear), alpha = 0
    atlas[:, :, 0] = dom_rgb[0]
    atlas[:, :, 1] = dom_rgb[1]
    atlas[:, :, 2] = dom_rgb[2]

    # 1. Đổ ô vải mặt sau & bên trong cổ áo: u in [0.56..1.00], v in [0.52..1.00]
    bx0, by0 = int(atlas_size * 0.56), int(atlas_size * 0.52)
    bh, bw = atlas_size - by0, atlas_size - bx0
    # Thêm vân vải dệt cotton cực mịn (±3 cường độ) để mặt trong/lưng trông tự nhiên
    rng = np.random.default_rng(42)
    grain = rng.integers(-4, 5, size=(bh, bw, 1), dtype=np.int16)
    back_rgb = np.clip(np.array(dom_rgb, dtype=np.int16)[None, None, :] + grain, 0, 255).astype(np.uint8)
    atlas[by0:, bx0:, :3] = back_rgb
    atlas[by0:, bx0:, 3] = 255

    # 2. Cắt và phủ vùng Thân áo trước vào ô [0.02..0.54, 0.02..0.98]
    if category == "bottoms":
        tx0, tx1 = 0, sw
        ty0, ty1 = 0, sh
    else:
        v = prep2d.vertices
        tx0 = max(0, int(round(min(v["sh_l"][0], v["waist_l"][0], v["hem_l"][0]))))
        tx1 = min(sw, int(round(max(v["sh_r"][0], v["waist_r"][0], v["hem_r"][0]))) + 1)
        ty0 = max(0, int(round(min(v["collar_l"][1], v["collar_r"][1], v["sh_l"][1], v["sh_r"][1]))))
        ty1 = min(sh, int(round(v["hem_c"][1])) + 1)
        if tx1 - tx0 < 16:
            tx0, tx1 = 0, sw
        if ty1 - ty0 < 16:
            ty0, ty1 = 0, sh

    torso_crop = _fill_solid_rgb_bleed(src_rgba[ty0:ty1, tx0:tx1], dom_rgb)
    # Hình khối 3D của GarmentMesh3D đã có sẵn đường cong cầu vai và lỗ khoét cổ tròn hở 3D,
    # nên toàn bộ ô UV thân áo giữ vải đục (alpha=255) với nền RGB màu vải chủ đạo (chống mọi vết cắt răng cưa)
    torso_crop[:, :, 3] = 255

    fx0 = int(atlas_size * 0.02)
    fx1 = int(atlas_size * 0.54)
    fy0 = int(atlas_size * 0.02)
    fy1 = int(atlas_size * 0.98)
    torso_resized = cv2.resize(torso_crop, (fx1 - fx0, fy1 - fy0), interpolation=cv2.INTER_AREA)
    atlas[fy0:fy1, fx0:fx1] = torso_resized

    # 3. Cắt và phủ vùng Tay áo trái & phải (nếu áo có tay) vào [0.57..0.77] và [0.79..0.99], v in [0.02..0.48]
    sleeve_type = prep2d.sleeve_type if category != "bottoms" else "none"
    if category != "bottoms" and prep2d.has_sleeves:
        v = prep2d.vertices
        sy0 = max(0, int(round(min(v["sh_l"][1], v["sh_r"][1]))))
        sy1 = min(
            sh,
            int(
                round(
                    max(
                        v.get("sl_l_in", (0, sh * 0.45))[1],
                        v.get("sl_r_in", (0, sh * 0.45))[1],
                        v["armpit_l"][1],
                    )
                )
            )
            + 4,
        )
        sy1 = max(sy0 + 16, sy1)

        # Tay trái (cột [0 .. tx0])
        l_x1 = max(8, min(sw, int(round(v["sh_l"][0])) + 6))
        l_crop = _fill_solid_rgb_bleed(src_rgba[sy0:sy1, 0:l_x1], dom_rgb)
        l_crop[:, :, 3] = 255  # Mesh ống tay 3D đã có hình dáng chuẩn -> giữ vải tay kín đều

        # Tay phải (cột [tx1 .. sw])
        r_x0 = max(0, min(sw - 8, int(round(v["sh_r"][0])) - 6))
        r_crop = _fill_solid_rgb_bleed(src_rgba[sy0:sy1, r_x0:sw], dom_rgb)
        r_crop[:, :, 3] = 255

        sv0, sv1 = int(atlas_size * 0.02), int(atlas_size * 0.48)
        lu0, lu1 = int(atlas_size * 0.57), int(atlas_size * 0.77)
        ru0, ru1 = int(atlas_size * 0.79), int(atlas_size * 0.99)
        atlas[sv0:sv1, lu0:lu1] = cv2.resize(l_crop, (lu1 - lu0, sv1 - sv0), interpolation=cv2.INTER_AREA)
        atlas[sv0:sv1, ru0:ru1] = cv2.resize(r_crop, (ru1 - ru0, sv1 - sv0), interpolation=cv2.INTER_AREA)

    # 4. Sinh lưới 3D khớp loại trang phục
    if category == "bottoms":
        mesh = build_bottoms_garment_mesh_3d(chest_depth=chest_depth)
    else:
        mesh = build_top_garment_mesh_3d(
            category=category,
            sleeve_type=sleeve_type,  # type: ignore[arg-type]
            chest_depth=chest_depth,
        )

    return PreparedGarment3D(
        mesh=mesh,
        atlas_rgba=np.ascontiguousarray(atlas),
        dominant_rgb=dom_rgb,
        mean_luminance=prep2d.mean_luminance,
        category=category,
        sleeve_type=sleeve_type,
        chest_depth=chest_depth,
    )
