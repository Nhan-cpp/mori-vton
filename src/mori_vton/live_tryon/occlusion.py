"""Limb occlusion for live try-on (V2): keep the user's forearms/hands visible over the garment.

Hệ thương mại (Snap Lens Studio) dùng một "Body Mesh" làm occluder che phần áo nằm sau cơ thể người
dùng. Không dùng SMPL được, nên V2 dựng occluder dạng ống (capsule) từ landmark MediaPipe:

- tay áo ngắn: cẳng tay + bàn tay luôn lộ; tay áo dài: chỉ bàn tay; áo không tay: cả cánh tay;
  quần/váy: cả cánh tay;
- một đoạn tay chỉ bị bỏ qua khi nó nằm rõ ràng SAU mặt phẳng vai (độ sâu MediaPipe), ví dụ tay
  vòng ra sau lưng hoặc tay xa khi xoay người mạnh;
- bán kính theo nhân trắc học, tỉ lệ với chiều rộng vai thật.

Việc khoét thực hiện trên alpha của lớp áo trong ROI (CPU, khử răng cưa), dùng chung cho nhánh
3D ModernGL và nhánh 2D.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .pose_tracker import PoseFrame

# Bán kính theo chiều rộng vai (vai ~36-40 cm): bắp tay ~5 cm, cẳng tay ~4.2 cm, nửa bàn tay ~4.3 cm
_R_UPPER = 0.135
_R_FORE = 0.115
_R_HAND = 0.115
_HAND_LEN = 0.30  # khi thiếu landmark ngón trỏ: kéo dài cổ tay theo hướng cẳng tay


@dataclass(frozen=True)
class LimbSegment:
    a: tuple[float, float]
    b: tuple[float, float]
    radius: float
    kind: str  # upper | fore | hand
    # Đầu `a` cắt phẳng (không bo tròn) để không khoét lẹm vào gấu tay áo/cổ tay áo phía trên khớp
    round_a: bool = False
    round_b: bool = True


def _pt(pose: PoseFrame, name: str, min_conf: float) -> np.ndarray | None:
    if pose.confidences.get(name, 0.0) < min_conf:
        return None
    if name in pose.landmarks_3d:
        return np.asarray(pose.landmarks_3d[name], dtype=np.float64)
    if name in pose.landmarks:
        x, y = pose.landmarks[name]
        return np.array([x, y, 0.0], dtype=np.float64)
    return None


def limb_segments(
    pose: PoseFrame,
    *,
    shoulder_width_px: float,
    sleeve_type: str,
    category: str,
    min_conf: float = 0.35,
    behind_margin: float = 0.15,
    spine: tuple[tuple[float, float], tuple[float, float]] | None = None,
    torso_half_width: float = 0.62,
) -> list[LimbSegment]:
    """Capsules that must stay visible over the garment for this pose (image px).

    `spine` = (trung điểm vai, giữa hông) theo ảnh: đoạn tay nằm ngoài bề ngang thân
    (> `torso_half_width` x chiều rộng vai tính từ trục sống lưng) luôn nhìn thấy được, kể cả khi nó hơi
    lùi sau mặt phẳng vai (người xoay), nên luôn được khoét; chỉ đoạn vừa sau vai vừa nằm trong bề
    ngang thân mới bị coi là bị thân che.
    """
    if not pose.detected or shoulder_width_px <= 1.0:
        return []
    s = float(shoulder_width_px)
    if category == "bottoms":
        kinds = ("upper", "fore", "hand")
    elif sleeve_type == "none":
        kinds = ("upper", "fore", "hand")
    elif sleeve_type == "long":
        kinds = ("hand",)
    else:
        kinds = ("fore", "hand")

    zs = [p[2] for p in (_pt(pose, "left_shoulder", 0.18), _pt(pose, "right_shoulder", 0.18)) if p is not None]
    z_sh = float(np.mean(zs)) if zs else 0.0

    if spine is not None:
        top = np.asarray(spine[0], dtype=np.float64)
        axis = np.asarray(spine[1], dtype=np.float64) - top
        n_axis = float(np.linalg.norm(axis))
        axis = axis / n_axis if n_axis > 1e-6 else np.array([0.0, 1.0])
    else:
        top = axis = None

    def outside_torso(p: np.ndarray) -> bool:
        if top is None or axis is None:
            return False
        d = p[:2] - top
        return abs(float(d[0] * axis[1] - d[1] * axis[0])) > torso_half_width * s

    def behind(*pts: np.ndarray) -> bool:
        # MediaPipe: z càng nhỏ càng gần camera -> sau vai khi z - z_sh > margin, trừ khi ló ra ngoài thân
        if all(outside_torso(p) for p in pts):
            return False
        return float(np.mean([p[2] for p in pts])) - z_sh > behind_margin * s

    fw, fh = pose.frame_size

    def off_frame(p: np.ndarray | None) -> bool:
        return p is not None and fw > 0 and fh > 0 and not (0.0 <= p[0] < fw and 0.0 <= p[1] < fh)

    out: list[LimbSegment] = []
    for side in ("left", "right"):
        sh = _pt(pose, f"{side}_shoulder", 0.18)
        el = _pt(pose, f"{side}_elbow", min_conf)
        wr = _pt(pose, f"{side}_wrist", min_conf)
        ix = _pt(pose, f"{side}_index", min_conf)
        # MediaPipe vẫn dự đoán vị trí khớp nằm ngoài khung (visibility thấp): đoạn tay từ khớp chắc chắn
        # trong khung đi ra mép khung vẫn nhìn thấy được, nên chấp nhận đầu mút ngoài khung đó
        # (chỉ cho cẳng tay; bàn tay của cổ tay ngoài khung cũng nằm ngoài khung nên bỏ).
        wrist_in_frame = wr is not None
        if el is not None and wr is None:
            wr_lo = _pt(pose, f"{side}_wrist", 0.05)
            wr = wr_lo if off_frame(wr_lo) else None
        if el is None and wr is not None:
            el_lo = _pt(pose, f"{side}_elbow", 0.05)
            el = el_lo if off_frame(el_lo) else None
        if "upper" in kinds and sh is not None and el is not None and not behind(el):
            a = sh[:2] + 0.15 * (el[:2] - sh[:2])
            out.append(LimbSegment((float(a[0]), float(a[1])), (float(el[0]), float(el[1])), _R_UPPER * s, "upper", round_a=True))
        if "fore" in kinds and el is not None and wr is not None and not behind(el, wr):
            # khuỷu tay lộ ra dưới gấu tay ngắn -> bo tròn cả hai đầu
            out.append(LimbSegment((float(el[0]), float(el[1])), (float(wr[0]), float(wr[1])), _R_FORE * s, "fore", round_a=True))
        if "hand" in kinds and wr is not None and wrist_in_frame and not behind(wr):
            if ix is not None and float(np.linalg.norm(ix[:2] - wr[:2])) > 0.05 * s:
                tip = ix[:2]
            elif el is not None:
                d = wr[:2] - el[:2]
                n = float(np.linalg.norm(d))
                tip = wr[:2] + (d / n) * (_HAND_LEN * s) if n > 1e-3 else wr[:2] + np.array([0.0, _HAND_LEN * s])
            else:
                tip = wr[:2] + np.array([0.0, _HAND_LEN * s])
            out.append(LimbSegment((float(wr[0]), float(wr[1])), (float(tip[0]), float(tip[1])), _R_HAND * s, "hand"))
    return out


def guided_filter_gray(guide: np.ndarray, src: np.ndarray, radius: int, eps: float) -> np.ndarray:
    """Fast O(N) guided filter (He, Sun & Tang, ECCV 2010) with a grayscale guide; float32 in/out."""
    k = (2 * radius + 1, 2 * radius + 1)
    mean_i = cv2.boxFilter(guide, cv2.CV_32F, k)
    mean_p = cv2.boxFilter(src, cv2.CV_32F, k)
    corr_ip = cv2.boxFilter(guide * src, cv2.CV_32F, k)
    corr_ii = cv2.boxFilter(guide * guide, cv2.CV_32F, k)
    var_i = corr_ii - mean_i * mean_i
    cov_ip = corr_ip - mean_i * mean_p
    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i
    return cv2.boxFilter(a, cv2.CV_32F, k) * guide + cv2.boxFilter(b, cv2.CV_32F, k)


def refine_limb_mask(mask_u8: np.ndarray, guide_bgr: np.ndarray, radius: int, eps: float = 2e-3) -> np.ndarray:
    """Snap a coarse limb mask (uint8, 255 = limb) to image edges of the camera frame (guided filter).

    Mặt nạ tay dựng từ landmark chỉ là ống tròn xấp xỉ; lọc dẫn hướng theo ảnh camera kéo biên mặt nạ
    về đúng mép tay thật (tay da/áo khác màu áo cũ), nên không lộ viền áo cũ quanh tay và không phủ
    mép tay. Chỉ tác động trong dải gần ống (vùng xa ống giữ nguyên bằng 0).
    """
    if radius < 1 or not mask_u8.any():
        return mask_u8
    ys, xs = np.nonzero(mask_u8)
    pad = 2 * radius + 2
    h, w = mask_u8.shape
    y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad + 1)
    x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad + 1)
    gray = cv2.cvtColor(np.ascontiguousarray(guide_bgr[y0:y1, x0:x1]), cv2.COLOR_BGR2GRAY).astype(np.float32) * (1.0 / 255.0)
    p = mask_u8[y0:y1, x0:x1].astype(np.float32) * (1.0 / 255.0)
    q = guided_filter_gray(gray, p, radius, eps)
    band = cv2.dilate(mask_u8[y0:y1, x0:x1], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)))
    q = np.clip(q, 0.0, 1.0)
    q[band == 0] = 0.0
    out = mask_u8.copy()
    out[y0:y1, x0:x1] = np.round(q * 255.0).astype(np.uint8)
    return out


def _draw_capsules(shape: tuple[int, int], roi_origin: tuple[int, int], segments: list[LimbSegment], radius_scale: float) -> np.ndarray:
    """Anti-aliased uint8 mask (255 = limb) of the capsules, radii scaled by `radius_scale`."""
    mask = np.zeros(shape, dtype=np.uint8)
    ox, oy = roi_origin
    shift = 2  # vẽ sub-pixel (1/4 px)
    k = float(1 << shift)
    for sg in segments:
        a = np.array([sg.a[0] - ox, sg.a[1] - oy], dtype=np.float64)
        b = np.array([sg.b[0] - ox, sg.b[1] - oy], dtype=np.float64)
        r = max(1.0, float(sg.radius) * radius_scale)
        d = b - a
        n = float(np.linalg.norm(d))
        perp = np.array([-d[1], d[0]]) / n if n > 1e-6 else np.array([1.0, 0.0])
        poly = np.stack([a + perp * r, b + perp * r, b - perp * r, a - perp * r])
        cv2.fillConvexPoly(mask, np.round(poly * k).astype(np.int32), 255, lineType=cv2.LINE_AA, shift=shift)
        rr = int(round(r * k))
        if sg.round_a:
            cv2.circle(mask, (int(round(a[0] * k)), int(round(a[1] * k))), rr, 255, -1, cv2.LINE_AA, shift)
        if sg.round_b:
            cv2.circle(mask, (int(round(b[0] * k)), int(round(b[1] * k))), rr, 255, -1, cv2.LINE_AA, shift)
    return mask


def carve_alpha(
    alpha: np.ndarray,
    roi_origin: tuple[int, int],
    segments: list[LimbSegment],
    *,
    guide_bgr: np.ndarray | None = None,
    guide_radius: int = 0,
) -> np.ndarray:
    """Return `alpha` (ROI-local) with the limb capsules removed (anti-aliased).

    Nhận float [0,1] (trả float) hoặc uint8 [0,255] (trả uint8, dùng cho bước ghép ảnh nhanh).
    `guide_bgr` (ảnh camera cùng ROI) + `guide_radius` > 0 bật tinh chỉnh biên bằng lọc dẫn hướng.
    """
    if not segments:
        return alpha
    h, w = alpha.shape[:2]
    refine = guide_bgr is not None and guide_radius > 0
    mask = _draw_capsules((h, w), roi_origin, segments, 1.0)
    if refine:
        # "trimap": lõi (nửa bán kính) chắc chắn là tay nên luôn khoét; lọc dẫn hướng chỉ quyết định dải
        # biên. Không có lõi, cấu trúc mảnh hơn cửa sổ lọc (bàn tay vừa ló ở mép khung) bị lọc mất.
        core = _draw_capsules((h, w), roi_origin, segments, 0.5)
        mask = np.maximum(refine_limb_mask(mask, guide_bgr, guide_radius), core)
    if alpha.dtype == np.uint8:
        return cv2.multiply(alpha, cv2.bitwise_not(mask), scale=1.0 / 255.0)
    keep = 1.0 - mask.astype(np.float32) / 255.0
    return alpha * keep
