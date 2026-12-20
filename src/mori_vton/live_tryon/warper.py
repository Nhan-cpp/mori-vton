"""Real-time Piecewise Affine Mesh Warping & Photometric Blending for Live 2D Try-On.

Chạy hoàn toàn trên OpenCV/NumPy (~2-5 ms/frame ở 640×480 hoặc 1280×720):
- Ánh xạ lưới tam giác dựng sẵn của trang phục lên khớp người đã lọc One-Euro.
- Tự đồng bộ vai trái/phải theo tọa độ ảnh (tránh xoắn áo khi bật/tắt lật gương).
- Tự ngoại suy hông khi người ngồi gần webcam chỉ thấy vai/ngực.
- Cân bằng ánh sáng nhẹ + đổ bóng trụ biên 3D + feathering viền tự nhiên.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

from .garment_prep import PreparedGarment
from .pose_tracker import PoseFrame


@dataclass
class LiveAdjustments:
    width_scale: float = 1.0
    length_scale: float = 1.0
    offset_y: float = 0.0  # Tỉ lệ theo chiều cao thân áo (-0.30 .. +0.30)
    offset_x: float = 0.0  # Tỉ lệ theo chiều rộng thân áo (-0.30 .. +0.30)
    enable_lighting_match: bool = True


def _pt(landmarks: dict[str, tuple[float, float]], name: str) -> np.ndarray | None:
    val = landmarks.get(name)
    if val is None:
        return None
    return np.array([val[0], val[1]], dtype=np.float32)


def _pair_lr(
    landmarks: dict[str, tuple[float, float]],
    confidences: dict[str, float],
    left_key: str,
    right_key: str,
    *,
    min_conf: float = 0.25,
) -> tuple[np.ndarray | None, np.ndarray | None, bool]:
    """Return (image_left_pt, image_right_pt, swapped_flag) ordered by x coordinate."""
    pl = _pt(landmarks, left_key) if confidences.get(left_key, 0.0) >= min_conf else None
    pr = _pt(landmarks, right_key) if confidences.get(right_key, 0.0) >= min_conf else None
    if pl is not None and pr is not None:
        if pl[0] <= pr[0]:
            return pl, pr, False
        return pr, pl, True
    return pl, pr, False


def _compute_top_target_vertices(
    garment: PreparedGarment,
    pose: PoseFrame,
    adj: LiveAdjustments,
) -> dict[str, np.ndarray] | None:
    lms = pose.landmarks
    confs = pose.confidences

    sh_l, sh_r, swapped = _pair_lr(lms, confs, "left_shoulder", "right_shoulder", min_conf=0.28)
    if sh_l is None or sh_r is None:
        return None

    sh_vec = sh_r - sh_l
    sh_dist = float(np.linalg.norm(sh_vec))
    if sh_dist < 18.0:
        return None

    u_right = sh_vec / sh_dist
    # Vector vuông góc hướng xuống dưới ảnh
    u_down_perp = np.array([-u_right[1], u_right[0]], dtype=np.float32)
    if u_down_perp[1] < 0.0:
        u_down_perp = -u_down_perp

    sh_mid = 0.5 * (sh_l + sh_r)

    # Lấy hông nếu thấy rõ; nếu ngồi gần webcam chỉ thấy phần trên thì ngoại suy theo tỉ lệ giải phẫu
    hip_l_raw, hip_r_raw, _ = _pair_lr(lms, confs, "left_hip", "right_hip", min_conf=0.25)
    natural_aspect = garment.torso_height_px / max(1.0, garment.torso_width_px)
    natural_aspect = float(np.clip(natural_aspect, 1.15, 2.35 if garment.category == "one-pieces" else 1.75))

    if hip_l_raw is not None and hip_r_raw is not None:
        hip_mid_raw = 0.5 * (hip_l_raw + hip_r_raw)
        torso_vec = hip_mid_raw - sh_mid
        torso_h_raw = float(np.linalg.norm(torso_vec))
        if torso_h_raw > sh_dist * 0.55:
            u_down = torso_vec / torso_h_raw
            hip_dist_raw = float(np.linalg.norm(hip_r_raw - hip_l_raw))
        else:
            u_down = u_down_perp
            torso_h_raw = sh_dist * 1.38
            hip_dist_raw = sh_dist * 0.78
    else:
        u_down = u_down_perp
        torso_h_raw = sh_dist * 1.38
        hip_dist_raw = sh_dist * 0.78

    # Khớp vai BlazePose nằm bên trong mép ngoài bắp vai -> nở nhẹ để ôm trọn vai & thân áo
    body_w = sh_dist * 1.24 * float(adj.width_scale)
    hip_w = max(hip_dist_raw * 1.34, sh_dist * 1.06) * float(adj.width_scale)

    if garment.category == "one-pieces":
        cloth_h = max(torso_h_raw * 1.68, body_w * natural_aspect) * float(adj.length_scale)
    else:
        # Chiều dài áo rơi tự nhiên hơi qua xương hông (khoảng 1.12x khoảng vai-hông)
        cloth_h = max(torso_h_raw * 1.14, body_w * natural_aspect * 0.88) * float(adj.length_scale)

    # Dịch chuyển theo thanh trượt tinh chỉnh của người dùng
    origin_shift = u_right * (adj.offset_x * body_w) + u_down * (adj.offset_y * cloth_h)
    top_center = sh_mid - u_down * (0.10 * cloth_h) + origin_shift

    # Độ rủ cổ áo bám theo đúng tỉ lệ cổ thật của ảnh áo (tránh tạo khe chữ V giả trên áo cổ tròn)
    src_col_top = min(garment.vertices["collar_l"][1], garment.vertices["collar_r"][1])
    src_neck_frac = max(0.0, min(0.16, (garment.vertices["neck"][1] - src_col_top) / max(1.0, garment.torso_height_px)))
    neck_drop = src_neck_frac * cloth_h
    armpit_y = 0.32 * cloth_h if garment.category != "one-pieces" else 0.22 * cloth_h
    waist_y = 0.64 * cloth_h if garment.category != "one-pieces" else 0.54 * cloth_h

    half_sh = 0.5 * body_w
    half_armpit = 0.5 * (body_w * 0.96)
    half_waist = 0.5 * (0.45 * body_w + 0.55 * hip_w)
    half_hem = 0.5 * (hip_w * (1.12 if garment.category == "one-pieces" else 1.04))

    # Góc vai hơi xuôi ra ngoài, hai đỉnh vai-cổ nâng nhẹ ôm sát đường cầu vai
    dst: dict[str, np.ndarray] = {
        "sh_l": top_center - u_right * half_sh + u_down * (0.05 * cloth_h),
        "collar_l": top_center - u_right * (0.24 * body_w),
        "neck": top_center + u_down * neck_drop,
        "collar_r": top_center + u_right * (0.24 * body_w),
        "sh_r": top_center + u_right * half_sh + u_down * (0.05 * cloth_h),
        "armpit_l": top_center - u_right * half_armpit + u_down * armpit_y,
        "chest_c": top_center + u_down * armpit_y,
        "armpit_r": top_center + u_right * half_armpit + u_down * armpit_y,
        "waist_l": top_center - u_right * half_waist + u_down * waist_y,
        "waist_c": top_center + u_down * waist_y,
        "waist_r": top_center + u_right * half_waist + u_down * waist_y,
        "hem_l": top_center - u_right * half_hem + u_down * cloth_h,
        "hem_c": top_center + u_down * cloth_h,
        "hem_r": top_center + u_right * half_hem + u_down * cloth_h,
    }

    if garment.has_sleeves:
        # Ánh xạ khuỷu tay & cổ tay theo đúng phía ảnh (image-left vs image-right)
        l_elbow_key = "right_elbow" if swapped else "left_elbow"
        r_elbow_key = "left_elbow" if swapped else "right_elbow"
        l_wrist_key = "right_wrist" if swapped else "left_wrist"
        r_wrist_key = "left_wrist" if swapped else "right_wrist"

        def _perp_outward(axis_vec: np.ndarray, sh_anchor: np.ndarray, armpit_anchor: np.ndarray) -> np.ndarray:
            length = max(8.0, float(np.linalg.norm(axis_vec)))
            au = axis_vec / length
            perp = np.array([-au[1], au[0]], dtype=np.float32)
            if float(np.dot(perp, sh_anchor - armpit_anchor)) < 0.0:
                perp = -perp
            return perp

        def _populate_sleeve(
            prefix: str,
            sh_anchor: np.ndarray,
            armpit_anchor: np.ndarray,
            side_sign: float,
            elbow_key: str,
            wrist_key: str,
        ) -> None:
            elbow = _pt(lms, elbow_key) if confs.get(elbow_key, 0.0) >= 0.25 else None
            wrist = _pt(lms, wrist_key) if confs.get(wrist_key, 0.0) >= 0.22 else None

            if garment.sleeve_type == "long":
                if elbow is not None:
                    el_pt = elbow + origin_shift
                else:
                    el_pt = sh_anchor + u_down * (0.44 * cloth_h) + u_right * (side_sign * 0.20 * body_w)

                if wrist is not None:
                    wr_pt = wrist + origin_shift
                else:
                    upper_v = el_pt - sh_anchor
                    upper_l = max(12.0, float(np.linalg.norm(upper_v)))
                    wr_pt = el_pt + (upper_v / upper_l) * (upper_l * 0.90)

                perp_el = _perp_outward(el_pt - sh_anchor, sh_anchor, armpit_anchor)
                perp_wr = _perp_outward(wr_pt - el_pt, sh_anchor, armpit_anchor)
                el_w = 0.20 * body_w
                wr_w = 0.16 * body_w

                dst[f"{prefix}_el_out"] = el_pt + perp_el * (0.55 * el_w)
                dst[f"{prefix}_el_in"] = el_pt - perp_el * (0.45 * el_w)
                dst[f"{prefix}_out"] = wr_pt + perp_wr * (0.55 * wr_w)
                dst[f"{prefix}_in"] = wr_pt - perp_wr * (0.45 * wr_w)
            else:
                if elbow is not None:
                    arm_dir = (elbow + origin_shift) - sh_anchor
                    arm_len = float(np.linalg.norm(arm_dir))
                    if arm_len > 10.0:
                        tip = sh_anchor + (arm_dir / arm_len) * min(arm_len * 0.58, 0.34 * cloth_h)
                    else:
                        tip = sh_anchor + u_down * (0.24 * cloth_h) + u_right * (side_sign * 0.22 * body_w)
                else:
                    tip = sh_anchor + u_down * (0.24 * cloth_h) + u_right * (side_sign * 0.24 * body_w)

                perp = _perp_outward(tip - sh_anchor, sh_anchor, armpit_anchor)
                cuff_w = 0.24 * body_w
                p_out = tip + perp * (0.58 * cuff_w)
                p_in = tip - perp * (0.42 * cuff_w)
                p_cap = 0.5 * (sh_anchor + p_out) + perp * (0.06 * body_w)

                dst[f"{prefix}_cap"] = p_cap
                dst[f"{prefix}_out"] = p_out
                dst[f"{prefix}_in"] = p_in

        _populate_sleeve("sl_l", dst["sh_l"], dst["armpit_l"], -1.0, l_elbow_key, l_wrist_key)
        _populate_sleeve("sl_r", dst["sh_r"], dst["armpit_r"], +1.0, r_elbow_key, r_wrist_key)

    return dst


def _compute_bottoms_target_vertices(
    garment: PreparedGarment,
    pose: PoseFrame,
    adj: LiveAdjustments,
) -> dict[str, np.ndarray] | None:
    lms = pose.landmarks
    confs = pose.confidences

    hip_l, hip_r, _ = _pair_lr(lms, confs, "left_hip", "right_hip", min_conf=0.28)
    if hip_l is None or hip_r is None:
        return None

    hip_vec = hip_r - hip_l
    hip_dist = float(np.linalg.norm(hip_vec))
    if hip_dist < 16.0:
        return None

    u_right = hip_vec / hip_dist
    u_down = np.array([-u_right[1], u_right[0]], dtype=np.float32)
    if u_down[1] < 0.0:
        u_down = -u_down

    hip_mid = 0.5 * (hip_l + hip_r)
    knee_l, knee_r, _ = _pair_lr(lms, confs, "left_knee", "right_knee", min_conf=0.25)
    ankle_l, ankle_r, _ = _pair_lr(lms, confs, "left_ankle", "right_ankle", min_conf=0.25)

    hip_w = hip_dist * 1.48 * float(adj.width_scale)
    if knee_l is not None and knee_r is not None:
        knee_mid = 0.5 * (knee_l + knee_r)
        upper_leg = max(hip_dist * 0.9, float(np.linalg.norm(knee_mid - hip_mid)))
    else:
        upper_leg = hip_dist * 1.85

    if ankle_l is not None and ankle_r is not None:
        ankle_mid = 0.5 * (ankle_l + ankle_r)
        full_leg = max(upper_leg * 1.4, float(np.linalg.norm(ankle_mid - hip_mid)))
    else:
        full_leg = upper_leg * 1.95

    leg_h = full_leg * float(adj.length_scale)
    shift = u_right * (adj.offset_x * hip_w) + u_down * (adj.offset_y * leg_h)
    top_c = hip_mid - u_down * (0.08 * leg_h) + shift

    y1 = 0.34 * leg_h
    y2 = 0.66 * leg_h
    return {
        "hip_l": top_c - u_right * (0.50 * hip_w),
        "hip_c": top_c,
        "hip_r": top_c + u_right * (0.50 * hip_w),
        "thigh_l": top_c - u_right * (0.54 * hip_w) + u_down * y1,
        "crotch": top_c + u_down * y1,
        "thigh_r": top_c + u_right * (0.54 * hip_w) + u_down * y1,
        "knee_l": top_c - u_right * (0.48 * hip_w) + u_down * y2,
        "knee_c": top_c + u_down * y2,
        "knee_r": top_c + u_right * (0.48 * hip_w) + u_down * y2,
        "ankle_l": top_c - u_right * (0.44 * hip_w) + u_down * leg_h,
        "ankle_c": top_c + u_down * leg_h,
        "ankle_r": top_c + u_right * (0.44 * hip_w) + u_down * leg_h,
    }


def _apply_photometric_harmony(
    warped_bgr: np.ndarray,
    warped_alpha: np.ndarray,
    frame_roi_bgr: np.ndarray,
    garment_mean_lum: float,
) -> np.ndarray:
    """Apply subtle ambient brightness/color matching + soft 3D cylinder edge shading."""
    out = warped_bgr.astype(np.float32)
    h, w = out.shape[:2]

    # 1. Cân bằng nhẹ theo độ sáng môi trường xung quanh vùng áo (tránh hiệu ứng 'dán sticker')
    ring_mask = warped_alpha < 20
    if int(ring_mask.sum()) >= 32:
        ambient_bgr = frame_roi_bgr[ring_mask].mean(axis=0).astype(np.float32)
        ambient_lum = float(0.114 * ambient_bgr[0] + 0.587 * ambient_bgr[1] + 0.299 * ambient_bgr[2])
        # Điều chỉnh nhẹ độ sáng quanh chuẩn phòng 135 (kẹp chặt trong [0.82, 1.18] để giữ đúng màu áo thật)
        lum_ratio = float(np.clip(ambient_lum / 135.0, 0.72, 1.28))
        gain = 1.0 + 0.45 * (lum_ratio - 1.0)
        # Cân bằng sắc ấm/lạnh rất nhẹ (20%) từ ánh sáng phòng
        amb_norm = ambient_bgr / max(1.0, ambient_lum)
        tint = np.clip(1.0 + 0.18 * (amb_norm - 1.0), 0.90, 1.10)
        # Bảo vệ áo đen tuyền không bị bệt xám khi phòng quá sáng
        if garment_mean_lum < 55.0:
            gain = min(gain, 1.06)
        out *= gain * tint[None, None, :]

    # 2. Đổ bóng cong hình trụ nhẹ hai mép trái/phải thân áo (~7%) tạo khối 3D
    if w >= 8:
        x_norm = np.linspace(-1.0, 1.0, w, dtype=np.float32)
        cyl_shade = 1.0 - 0.08 * (x_norm * x_norm)
        out *= cyl_shade[None, :, None]

    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def warp_and_blend_garment(
    frame_bgr: np.ndarray,
    garment: PreparedGarment,
    pose: PoseFrame,
    adjustments: LiveAdjustments | None = None,
) -> tuple[np.ndarray, float, bool]:
    """Warp `garment` onto `frame_bgr` using piecewise affine triangles and alpha-blend.

    Returns `(composited_bgr, warp_ms, applied)`.
    """
    t0 = time.perf_counter()
    adj = adjustments or LiveAdjustments()
    layer = warp_garment_layer(frame_bgr, garment, pose, adj)
    if layer is None:
        return frame_bgr, (time.perf_counter() - t0) * 1000.0, False
    (roi_x0, roi_y0, roi_x1, roi_y1), cloth_bgr, alpha_u8 = layer

    # Làm mượt viền ngoài 1 lần trên toàn bộ áo sau khi ghép tam giác
    alpha_soft = cv2.GaussianBlur(alpha_u8, (3, 3), sigmaX=0.7)
    alpha_f = (alpha_soft.astype(np.float32) / 255.0)[:, :, None]

    out = frame_bgr.copy()
    frame_roi = out[roi_y0:roi_y1, roi_x0:roi_x1]
    blended = cloth_bgr.astype(np.float32) * alpha_f + frame_roi.astype(np.float32) * (1.0 - alpha_f)
    out[roi_y0:roi_y1, roi_x0:roi_x1] = np.clip(blended, 0.0, 255.0).astype(np.uint8)
    return out, (time.perf_counter() - t0) * 1000.0, True


def body_anchors_2d(garment: PreparedGarment, pose: PoseFrame) -> dict[str, tuple[float, float]]:
    """Body landmarks the 2D warper uses to place the garment (image px), for LiveBench/telemetry."""
    lms, confs = pose.landmarks, pose.confidences
    out: dict[str, tuple[float, float]] = {}
    if garment.category == "bottoms":
        hip_l, hip_r, _ = _pair_lr(lms, confs, "left_hip", "right_hip", min_conf=0.28)
        if hip_l is not None and hip_r is not None:
            hm = 0.5 * (hip_l + hip_r)
            out["hip_c"] = (float(hm[0]), float(hm[1]))
        kn_l, kn_r, _ = _pair_lr(lms, confs, "left_knee", "right_knee", min_conf=0.25)
        if kn_l is not None and kn_r is not None:
            km = 0.5 * (kn_l + kn_r)
            out["knee_c"] = (float(km[0]), float(km[1]))
        return out
    sh_l, sh_r, _ = _pair_lr(lms, confs, "left_shoulder", "right_shoulder", min_conf=0.28)
    if sh_l is None or sh_r is None:
        return out
    out["sh_l"] = (float(sh_l[0]), float(sh_l[1]))
    out["sh_r"] = (float(sh_r[0]), float(sh_r[1]))
    sh_mid = 0.5 * (sh_l + sh_r)
    sh_vec = sh_r - sh_l
    sh_dist = float(np.linalg.norm(sh_vec))
    if sh_dist < 1e-3:
        return out
    u_right = sh_vec / sh_dist
    u_down = np.array([-u_right[1], u_right[0]], dtype=np.float32)
    if u_down[1] < 0.0:
        u_down = -u_down
    hip_l_raw, hip_r_raw, _ = _pair_lr(lms, confs, "left_hip", "right_hip", min_conf=0.25)
    if hip_l_raw is not None and hip_r_raw is not None:
        hm = 0.5 * (hip_l_raw + hip_r_raw)
        if float(np.linalg.norm(hm - sh_mid)) > sh_dist * 0.55:
            out["hip_c"] = (float(hm[0]), float(hm[1]))
            return out
    hc = sh_mid + u_down * (sh_dist * 1.38)
    out["hip_c"] = (float(hc[0]), float(hc[1]))
    return out


def warp_garment_layer(
    frame_bgr: np.ndarray,
    garment: PreparedGarment,
    pose: PoseFrame,
    adjustments: LiveAdjustments | None = None,
) -> tuple[tuple[int, int, int, int], np.ndarray, np.ndarray] | None:
    """Warp the garment into an ROI layer. Returns `((x0, y0, x1, y1), cloth_bgr uint8, alpha uint8)`.

    Màu đã qua cân sáng nhẹ (nếu bật); alpha là alpha thô trước khi làm mềm biên.
    """
    if not pose.detected:
        return None

    adj = adjustments or LiveAdjustments()
    if garment.category == "bottoms":
        dst_pts = _compute_bottoms_target_vertices(garment, pose, adj)
    else:
        dst_pts = _compute_top_target_vertices(garment, pose, adj)

    if dst_pts is None:
        return None

    fh, fw = frame_bgr.shape[:2]
    all_dst = np.array(list(dst_pts.values()), dtype=np.float32)
    roi_x0 = max(0, int(np.floor(all_dst[:, 0].min())) - 3)
    roi_y0 = max(0, int(np.floor(all_dst[:, 1].min())) - 3)
    roi_x1 = min(fw, int(np.ceil(all_dst[:, 0].max())) + 4)
    roi_y1 = min(fh, int(np.ceil(all_dst[:, 1].max())) + 4)

    roi_w = roi_x1 - roi_x0
    roi_h = roi_y1 - roi_y0
    if roi_w < 8 or roi_h < 8:
        return None

    # Dùng bộ đệm BGRA đã chuyển sẵn trong PreparedGarment (0 ms copy thừa mỗi frame)
    src_bgra = garment.bgra
    sh_full, sw_full = src_bgra.shape[:2]
    roi_bgra = np.zeros((roi_h, roi_w, 4), dtype=np.uint8)

    for v0, v1, v2 in garment.triangles:
        if v0 not in dst_pts or v1 not in dst_pts or v2 not in dst_pts:
            continue
        src_tri = np.array(
            [garment.vertices[v0], garment.vertices[v1], garment.vertices[v2]],
            dtype=np.float32,
        )
        dst_tri = np.array(
            [dst_pts[v0], dst_pts[v1], dst_pts[v2]],
            dtype=np.float32,
        )

        # Kiểm tra diện tích tam giác đích tránh suy biến
        area = abs(
            (dst_tri[1, 0] - dst_tri[0, 0]) * (dst_tri[2, 1] - dst_tri[0, 1])
            - (dst_tri[2, 0] - dst_tri[0, 0]) * (dst_tri[1, 1] - dst_tri[0, 1])
        ) * 0.5
        if area < 2.0:
            continue

        sx, sy, sw, sh = cv2.boundingRect(src_tri)
        sx0 = max(0, sx)
        sy0 = max(0, sy)
        sx1 = min(sw_full, sx + sw)
        sy1 = min(sh_full, sy + sh)
        if sx1 - sx0 < 2 or sy1 - sy0 < 2:
            continue

        # Tọa độ tam giác đích quy về hệ trục của roi_bgra
        dst_local_roi = dst_tri - np.array([roi_x0, roi_y0], dtype=np.float32)
        dx, dy, dw, dh = cv2.boundingRect(dst_local_roi)
        dx0 = max(0, dx)
        dy0 = max(0, dy)
        dx1 = min(roi_w, dx + dw)
        dy1 = min(roi_h, dy + dh)
        patch_w = dx1 - dx0
        patch_h = dy1 - dy0
        if patch_w < 2 or patch_h < 2:
            continue

        src_tri_rel = src_tri - np.array([sx0, sy0], dtype=np.float32)
        dst_tri_rel = dst_local_roi - np.array([dx0, dy0], dtype=np.float32)

        src_patch = src_bgra[sy0:sy1, sx0:sx1]
        mat = cv2.getAffineTransform(src_tri_rel, dst_tri_rel)
        warped_patch = cv2.warpAffine(
            src_patch,
            mat,
            (patch_w, patch_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

        tri_mask = np.zeros((patch_h, patch_w), dtype=np.uint8)
        cv2.fillConvexPoly(tri_mask, np.round(dst_tri_rel).astype(np.int32), 255, lineType=cv2.LINE_AA)

        # Ghi đè theo mask tam giác (chống vết nứt 1px bằng anti-aliased edge + ưu tiên alpha cao hơn)
        sub_dst = roi_bgra[dy0:dy1, dx0:dx1]
        eff_alpha = ((warped_patch[:, :, 3].astype(np.uint16) * tri_mask.astype(np.uint16)) // 255).astype(np.uint8)
        take = eff_alpha > sub_dst[:, :, 3]
        sub_dst[take, :3] = warped_patch[take, :3]
        sub_dst[take, 3] = eff_alpha[take]

    alpha_u8 = roi_bgra[:, :, 3]
    if int(alpha_u8.max()) < 10:
        return None

    cloth_bgr = roi_bgra[:, :, :3]
    if adj.enable_lighting_match:
        frame_roi = frame_bgr[roi_y0:roi_y1, roi_x0:roi_x1]
        cloth_bgr = _apply_photometric_harmony(cloth_bgr, alpha_u8, frame_roi, garment.mean_luminance)
    return (roi_x0, roi_y0, roi_x1, roi_y1), np.ascontiguousarray(cloth_bgr), np.ascontiguousarray(alpha_u8)
