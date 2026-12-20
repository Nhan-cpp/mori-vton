"""Procedural 3D Garment Topology Mesh, 3D Body Rig Estimation, and Linear Blend Skinning (LBS).

Hoàn toàn không dùng SMPL/SMPL-X (100% mã nguồn mở MIT/Apache-2.0 thuần NumPy):
- Sinh lưới 3D có khối thật: lồng ngực dạng ellipsoid có độ phồng ngực/eo, vai bo cong,
  cổ áo hở (front scoop thấp hơn back collar để lộ chiều sâu cổ), và 2 ống tay áo dạng ống 3D.
- Hệ xương 6 khớp (Torso Upper/Lower + Left/Right Upper & Lower Arm) biến dạng bằng
  Linear Blend Skinning (LBS) vector hóa trên NumPy (~0.5–1.0 ms/frame).
- Hỗ trợ xoay góc 3D thật (yaw / pitch / roll) từ MediaPipe `world_landmarks` và ngoại suy
  thân dưới thông minh khi người dùng ngồi gần webcam không thấy khớp hông.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from .pose_tracker import PoseFrame

# Chỉ số xương trong hệ LBS
BONE_TORSO_TOP = 0
BONE_TORSO_BOT = 1
BONE_ARM_L_UP = 2
BONE_ARM_L_LO = 3
BONE_ARM_R_UP = 4
BONE_ARM_R_LO = 5
NUM_BONES = 6


@dataclass
class Live3DAdjustments:
    width_scale: float = 1.0
    length_scale: float = 1.0
    offset_y: float = 0.0
    offset_x: float = 0.0
    chest_depth: float = 1.0  # Độ sâu / phồng khối 3D lồng ngực (0.5 .. 1.6)
    enable_lighting_match: bool = True
    show_wireframe: bool = False


@dataclass
class GarmentMesh3D:
    """Rest-pose 3D garment mesh with UV coordinates and LBS skinning weights."""

    vertices: np.ndarray  # (V, 3) float32 canonical coords: x right [-0.5..0.5], y down [0..1], z toward camera
    uvs: np.ndarray  # (V, 2) float32 UV in [0..1] (v=0 top, v=1 bottom)
    indices: np.ndarray  # (T, 3) uint32 triangle indices (CCW front-facing in screen space)
    bone_weights: np.ndarray  # (V, 6) float32 normalized LBS weights
    is_front_mask: np.ndarray  # (V,) float32 (1.0 front surface, 0.0 back surface)
    sleeve_type: Literal["none", "short", "long"]
    category: str


@dataclass
class BodyRig3D:
    """3D body frame & 6-bone skinning transforms estimated from smoothed PoseFrame."""

    bone_matrices: np.ndarray  # (6, 4, 4) float32 transforms canonical -> camera pixel-space 3D
    neck_center_3d: np.ndarray  # (3,) float32 camera pixel-space center of neck occluder
    neck_axis_down: np.ndarray  # (3,) float32 unit vector along neck/spine downward
    neck_radius_px: float
    neck_height_px: float
    torso_width_px: float
    torso_height_px: float
    yaw_deg: float
    roll_deg: float
    hips_estimated: bool
    neck_axis_right: np.ndarray | None = None
    neck_axis_fwd: np.ndarray | None = None
    # Mốc cơ thể mà rig dùng để đặt áo (px ảnh): vai trái/phải theo ảnh, giữa hông (đo LiveBench)
    anchors: dict[str, tuple[float, float]] | None = None
    shoulder_width_px: float = 0.0  # chiều rộng vai thật (đã bù yaw), đơn vị cỡ người


@dataclass
class BodyProportionMemory:
    """Per-user torso proportions learned while the hips are clearly visible (V2).

    Khi người dùng lùi xa thấy hông, ghi lại tỉ lệ (vai->hông)/vai và hông/vai bằng EMA; khi ngồi sát
    webcam mất hông thì ngoại suy theo tỉ lệ của chính người đó thay cho hằng số 1.44/0.86.
    """

    torso_ratio: float | None = None
    hip_ratio: float | None = None
    samples: int = 0
    rate: float = 0.08
    min_samples: int = 6

    def reset(self) -> None:
        self.torso_ratio = None
        self.hip_ratio = None
        self.samples = 0

    @property
    def ready(self) -> bool:
        return self.samples >= self.min_samples and self.torso_ratio is not None

    def observe(self, torso_ratio: float, hip_ratio: float) -> None:
        if not (0.95 <= torso_ratio <= 1.90) or not (0.45 <= hip_ratio <= 1.20):
            return
        if self.torso_ratio is None or self.hip_ratio is None:
            self.torso_ratio, self.hip_ratio = torso_ratio, hip_ratio
        else:
            a = max(self.rate, 1.0 / (self.samples + 1))
            self.torso_ratio += a * (torso_ratio - self.torso_ratio)
            self.hip_ratio += a * (hip_ratio - self.hip_ratio)
        self.samples += 1


def _normalize(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-6:
        return fallback.astype(np.float32)
    return (v / n).astype(np.float32)


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - edge0) / max(1e-6, edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def build_top_garment_mesh_3d(
    *,
    category: str = "tops",
    sleeve_type: Literal["none", "short", "long"] = "short",
    chest_depth: float = 1.0,
    torso_rings: int = 18,
    torso_segments: int = 32,
    sleeve_rings: int = 9,
    sleeve_segments: int = 16,
) -> GarmentMesh3D:
    """Build procedural 3D torso + sleeve mesh with anatomical curvature & open collar."""
    verts: list[list[float]] = []
    uvs: list[list[float]] = []
    weights: list[list[float]] = []
    front_flags: list[float] = []
    tris: list[list[int]] = []

    is_dress = category == "one-pieces"
    height_max = 1.55 if is_dress else 1.0
    depth_scale = float(np.clip(chest_depth, 0.45, 1.80))

    # ==================== 1. 3D ELLIPSOIDAL TORSO SHELL ====================
    # UV Atlas layout:
    # - Front torso: u in [0.02, 0.54], v in [0.02, 0.98]
    # - Back solid fabric tile: u in [0.60, 0.96], v in [0.56, 0.94]
    cols = torso_segments + 1  # nhân đôi cột seam để UV không bị kéo ngược
    torso_base_idx = 0

    for r in range(torso_rings):
        v_frac = r / float(torso_rings - 1)  # 0 (cổ/vai) -> 1 (gấu áo)
        y_base = v_frac * height_max

        # Bề rộng giải phẫu dọc theo thân áo (mở rộng mượt từ cổ ra vai, ôm nhẹ ở eo)
        if v_frac < 0.14:
            # Đường cầu vai bo cong tự nhiên từ lỗ cổ tròn (0.235) ra mép vai (0.50)
            s = _smoothstep(0.0, 0.14, v_frac)
            rx = 0.235 + (0.50 - 0.235) * (s ** 0.70)
        elif v_frac < 0.42:
            # Ngực / nách
            s = (v_frac - 0.14) / 0.28
            rx = 0.50 - 0.03 * s
        elif v_frac < 0.74:
            # Eo hơi thon nhẹ
            s = (v_frac - 0.42) / 0.32
            rx = 0.47 - 0.02 * math.sin(s * math.pi)
        else:
            # Gấu áo thả tự nhiên (đầm liền hơi xòe)
            s = (v_frac - 0.74) / 0.26
            end_rx = 0.62 if is_dress else 0.49
            rx = 0.47 + (end_rx - 0.47) * s

        # Độ phồng khối 3D lồng ngực (phồng nhất quanh ngực v=0.28, gọn dần về cổ và gấu)
        chest_bulge = math.exp(-((v_frac - 0.28) / 0.26) ** 2)
        rz_front = (0.17 + 0.095 * chest_bulge) * depth_scale
        rz_back = (0.15 + 0.045 * chest_bulge) * depth_scale
        if v_frac < 0.12:
            collar_taper = 0.72 + 0.28 * _smoothstep(0.0, 0.12, v_frac)
            rz_front *= collar_taper
            rz_back *= collar_taper

        # Trọng số xương thân trên / thân dưới chuyển mượt ở vùng eo
        w_bot = _smoothstep(0.28, 0.78, v_frac)
        w_top = 1.0 - w_bot

        for c in range(cols):
            # theta = 0 (+X phải), pi/2 (+Z ngực trước), pi (-X trái), 3pi/2 (-Z lưng sau)
            theta = (c / float(torso_segments)) * (2.0 * math.pi)
            ct = math.cos(theta)
            st = math.sin(theta)

            x = rx * ct
            z = (rz_front if st >= 0.0 else rz_back) * st

            # Khoét cổ tròn 3D mượt: mặt trước võng chữ U tự nhiên, mép vai bo tròn không nhọn
            collar_decay = math.exp(-v_frac * 8.5)
            if st >= 0.0:
                y_scoop = 0.092 * (st ** 1.45) * collar_decay
                y_shoulder_lift = -0.012 * (1.0 - st) * collar_decay
            else:
                # Lưng cổ sau cao nhẹ ôm gáy
                y_scoop = -0.018 * (abs(st) ** 1.2) * collar_decay
                y_shoulder_lift = -0.012 * (1.0 - abs(st)) * collar_decay
            y = y_base + y_scoop + y_shoulder_lift

            verts.append([x, y, z])
            weights.append([w_top, w_bot, 0.0, 0.0, 0.0, 0.0])

            # Ánh xạ UV: chiếu phẳng orthographic theo x thật để cổ hẹp (rx=0.21) lấy đúng viền cổ flat-lay
            # thay vì chạm góc trong suốt, đồng thời bảo toàn nguyên tỷ lệ chữ/logo ngực
            if st >= -0.08:
                x_denom = max(0.50, rx)
                u_norm = min(1.0, max(0.0, 0.5 + x / (2.0 * x_denom)))
                u_atlas = 0.02 + u_norm * 0.52
                v_atlas = 0.02 + min(1.0, max(0.0, (y + 0.045) / (height_max + 0.045))) * 0.96
                uvs.append([u_atlas, v_atlas])
                front_flags.append(1.0)
            else:
                # Mặt sau lấy từ ô vải trơn đồng màu (không bị in ngược logo ra sau lưng)
                u_back = 0.62 + (0.5 - 0.5 * ct) * 0.32
                v_back = 0.58 + v_frac * 0.34
                uvs.append([u_back, v_back])
                front_flags.append(0.0)

    # Tạo tam giác thân áo với hướng CCW khi nhìn từ phía ngoài (+Z cho mặt trước)
    for r in range(torso_rings - 1):
        for c in range(torso_segments):
            i0 = torso_base_idx + r * cols + c
            i1 = i0 + 1
            i2 = i0 + cols
            i3 = i2 + 1
            # Kiểm tra winding: với theta tăng từ +X -> +Z -> -X, (i0 -> i1) đi sang trái trên mặt trước,
            # (i0 -> i2) đi xuống dưới (+Y), nên (i0, i1, i2) có pháp tuyến hướng RA NGOÀI (+Z) và CCW trên màn hình!
            tris.append([i0, i1, i2])
            tris.append([i1, i3, i2])

    # ==================== 2. 3D VOLUMETRIC TUBULAR SLEEVES ====================
    if sleeve_type in ("short", "long"):
        sleeve_len = 0.36 if sleeve_type == "short" else 0.90
        r_start = 0.118
        r_end = 0.098 if sleeve_type == "short" else 0.072
        s_cols = sleeve_segments + 1

        for side in (-1.0, 1.0):  # -1 = image-left, +1 = image-right
            up_bone = BONE_ARM_L_UP if side < 0 else BONE_ARM_R_UP
            lo_bone = BONE_ARM_L_LO if side < 0 else BONE_ARM_R_LO
            u_min, u_max = (0.57, 0.77) if side < 0 else (0.79, 0.99)
            base_v = len(verts)

            # Điểm gốc khớp vai của ống tay lồng mượt ngay trong hốc nách thân áo (không nhô sừng trên vai)
            sh_origin = np.array([side * 0.42, 0.23, 0.0], dtype=np.float32)
            # Hướng ống tay ở tư thế nghỉ (chếch xuống ngoài ~28 độ)
            arm_dir = _normalize(np.array([side * 0.42, 0.91, 0.0], dtype=np.float32), np.array([0.0, 1.0, 0.0]))
            # Vector pháp tuyến trên mặt phẳng XY vuông góc trục cánh tay (hướng lên trên vai)
            arm_up = np.array([-side * arm_dir[1], abs(arm_dir[0]), 0.0], dtype=np.float32)
            if arm_up[1] > 0:
                arm_up = -arm_up
            arm_up = _normalize(arm_up, np.array([0.0, -1.0, 0.0]))
            arm_fwd = np.array([0.0, 0.0, 1.0], dtype=np.float32)

            for r in range(sleeve_rings):
                t = r / float(sleeve_rings - 1)  # 0 (vai/nách) -> 1 (cổ tay áo)
                center = sh_origin + arm_dir * (t * sleeve_len)
                # Bo tròn nhẹ đầu vai (t=0 hơi thu gọn bên trong thân áo để chuyển tiếp cầu vai tự nhiên)
                cap_taper = 0.84 + 0.16 * _smoothstep(0.0, 0.22, t)
                rad_y = (r_start * (1.0 - t) + r_end * t) * cap_taper
                rad_z = rad_y * (0.90 * depth_scale)

                # Trộn xương mượt: gốc vai (t < 0.32) bám sát thân trên; giữa tay -> khuỷu -> cổ tay
                w_torso = 1.0 - _smoothstep(0.0, 0.34, t)
                w_arm_total = 1.0 - w_torso
                if sleeve_type == "long":
                    w_lo = w_arm_total * _smoothstep(0.38, 0.66, t)
                    w_up = w_arm_total - w_lo
                else:
                    w_up = w_arm_total
                    w_lo = 0.0

                w_vec = [0.0] * NUM_BONES
                w_vec[BONE_TORSO_TOP] = w_torso
                w_vec[up_bone] = w_up
                w_vec[lo_bone] = w_lo

                for c in range(s_cols):
                    phi = (c / float(sleeve_segments)) * (2.0 * math.pi)
                    cp = math.cos(phi)  # +1 mép trên vai, -1 mép dưới nách
                    sp = math.sin(phi)  # +1 mặt trước tay (+Z), -1 mặt sau tay (-Z)

                    pos = center + arm_up * (rad_y * cp) + arm_fwd * (rad_z * sp)
                    verts.append([float(pos[0]), float(pos[1]), float(pos[2])])
                    weights.append(w_vec)

                    if sp >= -0.05:
                        u_s = u_min + (t if side > 0 else (1.0 - t)) * (u_max - u_min)
                        v_s = 0.03 + (0.5 - 0.5 * cp) * 0.44
                        uvs.append([u_s, v_s])
                        front_flags.append(1.0)
                    else:
                        uvs.append([0.78, 0.75])
                        front_flags.append(0.0)

            for r in range(sleeve_rings - 1):
                for c in range(sleeve_segments):
                    i0 = base_v + r * s_cols + c
                    i1 = i0 + 1
                    i2 = i0 + s_cols
                    i3 = i2 + 1
                    if side > 0:
                        tris.append([i0, i1, i2])
                        tris.append([i1, i3, i2])
                    else:
                        tris.append([i0, i2, i1])
                        tris.append([i1, i2, i3])

    return GarmentMesh3D(
        vertices=np.asarray(verts, dtype=np.float32),
        uvs=np.asarray(uvs, dtype=np.float32),
        indices=np.asarray(tris, dtype=np.uint32),
        bone_weights=np.asarray(weights, dtype=np.float32),
        is_front_mask=np.asarray(front_flags, dtype=np.float32),
        sleeve_type=sleeve_type,
        category=category,
    )


def build_bottoms_garment_mesh_3d(
    *,
    chest_depth: float = 1.0,
    rings: int = 16,
    segments: int = 28,
) -> GarmentMesh3D:
    """Build procedural 3D skirt/pants front-back shell driven by hip/torso lower bones."""
    verts: list[list[float]] = []
    uvs: list[list[float]] = []
    weights: list[list[float]] = []
    front_flags: list[float] = []
    tris: list[list[int]] = []

    depth_scale = float(np.clip(chest_depth, 0.45, 1.80))
    cols = segments + 1
    for r in range(rings):
        vf = r / float(rings - 1)
        rx = 0.50 + 0.04 * math.sin(vf * math.pi * 0.6)
        rz = 0.24 * depth_scale
        y = vf * 1.45
        for c in range(cols):
            theta = (c / float(segments)) * (2.0 * math.pi)
            ct, st = math.cos(theta), math.sin(theta)
            verts.append([rx * ct, y, rz * st])
            weights.append([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
            if st >= -0.05:
                u_atlas = 0.02 + (0.5 + 0.5 * ct) * 0.52
                v_atlas = 0.02 + vf * 0.96
                uvs.append([u_atlas, v_atlas])
                front_flags.append(1.0)
            else:
                uvs.append([0.78, 0.75])
                front_flags.append(0.0)

    for r in range(rings - 1):
        for c in range(segments):
            i0 = r * cols + c
            i1 = i0 + 1
            i2 = i0 + cols
            i3 = i2 + 1
            tris.append([i0, i1, i2])
            tris.append([i1, i3, i2])

    return GarmentMesh3D(
        vertices=np.asarray(verts, dtype=np.float32),
        uvs=np.asarray(uvs, dtype=np.float32),
        indices=np.asarray(tris, dtype=np.uint32),
        bone_weights=np.asarray(weights, dtype=np.float32),
        is_front_mask=np.asarray(front_flags, dtype=np.float32),
        sleeve_type="none",
        category="bottoms",
    )


def build_neck_occluder_mesh(
    center_3d: np.ndarray,
    axis_down: np.ndarray,
    radius_px: float,
    height_px: float,
    segments: int = 20,
    axis_right: np.ndarray | None = None,
    axis_fwd: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a 3D tapered neck+chin cylinder mesh aligned with body yaw for crisp collar occlusion."""
    u_down = _normalize(axis_down, np.array([0.0, 1.0, 0.0]))
    if axis_right is not None and axis_fwd is not None:
        u_right = _normalize(axis_right, np.array([1.0, 0.0, 0.0]))
        u_fwd = _normalize(axis_fwd, np.array([0.0, 0.0, 1.0]))
    else:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        u_right = _normalize(ref - float(np.dot(ref, u_down)) * u_down, np.array([1.0, 0.0, 0.0]))
        u_fwd = _normalize(np.cross(u_right, u_down), np.array([0.0, 0.0, 1.0]))
        if u_fwd[2] < 0:
            u_fwd = -u_fwd

    rings = 7
    verts: list[list[float]] = []
    tris: list[list[int]] = []
    for r in range(rings):
        t = r / float(rings - 1)  # 0 = cằm/đầu (trên cổ áo), 1 = đáy cổ nằm gọn bên trong lỗ cổ áo
        y_off = (-0.90 + 1.08 * t) * height_px
        # Đỉnh trên (nằm phía trên cổ áo) hơi rộng để bảo vệ vùng cằm;
        # phần cổ đi xuống trong lỗ cổ có rad_z < rz_front của áo để chỉ che cổ sau
        # và tuyệt đối không xuyên thủng mặt trước cổ áo ngay cả khi xoay vai (yaw).
        if t < 0.35:
            rad_x = radius_px * 1.05
            rad_z = radius_px * 0.90
            z_back_shift = -0.02 * radius_px
        else:
            s = (t - 0.35) / 0.65
            rad_x = radius_px * (0.84 - 0.08 * s)
            rad_z = radius_px * (0.56 - 0.12 * s)
            z_back_shift = -0.08 * radius_px
        ring_c = center_3d + u_down * y_off + u_fwd * z_back_shift
        for c in range(segments):
            ang = (c / float(segments)) * 2.0 * math.pi
            p = ring_c + u_right * (rad_x * math.cos(ang)) + u_fwd * (rad_z * math.sin(ang))
            verts.append([float(p[0]), float(p[1]), float(p[2])])

    for r in range(rings - 1):
        for c in range(segments):
            cn = (c + 1) % segments
            i0 = r * segments + c
            i1 = r * segments + cn
            i2 = (r + 1) * segments + c
            i3 = (r + 1) * segments + cn
            tris.append([i0, i1, i2])
            tris.append([i1, i3, i2])

    return np.asarray(verts, dtype=np.float32), np.asarray(tris, dtype=np.uint32)


def _make_affine_4x4(
    origin: np.ndarray,
    x_axis: np.ndarray,
    y_axis: np.ndarray,
    z_axis: np.ndarray,
) -> np.ndarray:
    m = np.eye(4, dtype=np.float32)
    m[:3, 0] = x_axis
    m[:3, 1] = y_axis
    m[:3, 2] = z_axis
    m[:3, 3] = origin
    return m


def _pair_lr_3d(
    pose: PoseFrame,
    left_key: str,
    right_key: str,
    *,
    min_conf: float = 0.25,
) -> tuple[np.ndarray | None, np.ndarray | None, bool]:
    """Return (image_left_3d, image_right_3d, swapped) sorted by screen x coordinate."""
    confs = pose.confidences
    lms3 = pose.landmarks_3d
    lms2 = pose.landmarks

    def _get(k: str) -> np.ndarray | None:
        if confs.get(k, 0.0) < min_conf:
            return None
        if k in lms3:
            return np.array(lms3[k], dtype=np.float32)
        if k in lms2:
            return np.array([lms2[k][0], lms2[k][1], 0.0], dtype=np.float32)
        return None

    pl, pr = _get(left_key), _get(right_key)
    if pl is not None and pr is not None:
        if pl[0] <= pr[0]:
            return pl, pr, False
        return pr, pl, True
    return pl, pr, False


def estimate_body_rig_3d(
    pose: PoseFrame,
    *,
    category: str = "tops",
    adjustments: Live3DAdjustments | None = None,
    memory: BodyProportionMemory | None = None,
    arm_depth_scale: float = 0.20,
    arm_depth_relative: bool = False,
) -> BodyRig3D | None:
    """Compute 6-bone 3D skinning rig with yaw/pitch/roll and close-up hip extrapolation.

    Mặc định giữ đúng hành vi V1. V2 truyền `memory` (tỉ lệ thân của chính người dùng khi mất hông),
    `arm_depth_scale=1.0` và `arm_depth_relative=True` (độ sâu tay so với vai, đúng thang MediaPipe) để
    tay áo nằm trước thân áo khi tay đưa ra trước ngực.
    """
    if not pose.detected:
        return None
    adj = adjustments or Live3DAdjustments()
    fw, fh = pose.frame_size

    sh_l, sh_r, swapped = _pair_lr_3d(pose, "left_shoulder", "right_shoulder", min_conf=0.18)
    if sh_l is None or sh_r is None:
        return None

    sh_vec_2d = sh_r[:2] - sh_l[:2]
    sh_dist_2d = float(np.linalg.norm(sh_vec_2d))
    if sh_dist_2d < 18.0:
        return None

    # 1. Tính góc xoay vai 3D (Yaw) từ world_landmarks (m) hoặc z chuẩn hóa (kẹp an toàn trong [-48°, +48°])
    yaw_rad = 0.0
    wl = pose.world_landmarks
    if "left_shoulder" in wl and "right_shoulder" in wl:
        w_l = np.array(wl["right_shoulder" if swapped else "left_shoulder"], dtype=np.float32)
        w_r = np.array(wl["left_shoulder" if swapped else "right_shoulder"], dtype=np.float32)
        wdx = float(w_r[0] - w_l[0])
        wdz = float(w_r[2] - w_l[2])
        if abs(wdx) > 0.04:
            # MediaPipe z âm = gần camera -> đảo dấu sang hệ +Z hướng về camera
            yaw_rad = math.atan2(-wdz, abs(wdx))
    else:
        dz = float(sh_r[2] - sh_l[2])
        yaw_rad = math.atan2(-dz * 0.45, sh_dist_2d)

    yaw_rad = float(np.clip(yaw_rad * 0.72, -math.radians(36.0), math.radians(36.0)))
    # Bù co ngắn phối cảnh khi xoay nghiêng vai: chiều rộng thật = chiều rộng chiếu / cos(yaw)
    sh_dist_true = sh_dist_2d / max(0.76, math.cos(yaw_rad))

    u_right_2d = sh_vec_2d / sh_dist_2d
    roll_rad = math.atan2(float(u_right_2d[1]), float(u_right_2d[0]))

    # Hệ trục 3D thân trên (u_right, u_down, u_fwd) trực chuẩn có đủ yaw + roll
    u_right = np.array(
        [u_right_2d[0] * math.cos(yaw_rad), u_right_2d[1] * math.cos(yaw_rad), math.sin(yaw_rad)],
        dtype=np.float32,
    )
    u_right = _normalize(u_right, np.array([1.0, 0.0, 0.0]))

    u_down_perp = np.array([-u_right_2d[1], u_right_2d[0], 0.0], dtype=np.float32)
    if u_down_perp[1] < 0:
        u_down_perp = -u_down_perp

    sh_mid_2d = 0.5 * (sh_l[:2] + sh_r[:2])
    sh_mid = np.array([sh_mid_2d[0], sh_mid_2d[1], 0.0], dtype=np.float32)

    # 2. Ước lượng thông minh khi ngồi gần webcam (khớp hông khuất, độ tin cậy thấp hoặc sát mép dưới)
    hip_l, hip_r, _ = _pair_lr_3d(pose, "left_hip", "right_hip", min_conf=0.55)
    hips_visible = (
        hip_l is not None
        and hip_r is not None
        and (fh <= 0 or (hip_l[1] < fh * 0.92 and hip_r[1] < fh * 0.92))
    )
    hips_estimated = not hips_visible

    use_mem = memory is not None and memory.ready
    est_torso = (memory.torso_ratio if use_mem else 1.44) * sh_dist_true  # type: ignore[union-attr, operator]
    est_hip = (memory.hip_ratio if use_mem else 0.86) * sh_dist_true  # type: ignore[union-attr, operator]
    # Hông "đoán non" sát mép dưới khi cận cảnh: thân ngắn bất thường so với vai (hoặc so với tỉ lệ đã học)
    short_torso_thr = (0.80 * memory.torso_ratio) if use_mem else 0.98  # type: ignore[union-attr, operator]

    if hips_visible and hip_l is not None and hip_r is not None:
        hip_mid_2d = 0.5 * (hip_l[:2] + hip_r[:2])
        spine_2d = hip_mid_2d - sh_mid_2d
        torso_h_raw = float(np.linalg.norm(spine_2d))
        hip_dist_raw = float(np.linalg.norm(hip_r[:2] - hip_l[:2])) / max(0.74, math.cos(yaw_rad))
        if torso_h_raw < sh_dist_true * short_torso_thr:
            # Khi hông bị MediaPipe đoán non sát cạnh dưới khung cận cảnh -> ngoại suy theo độ rộng vai
            hips_estimated = True
            u_down = u_down_perp
            torso_h_raw = est_torso
            hip_dist_raw = est_hip
        else:
            u_down = _normalize(np.array([spine_2d[0], spine_2d[1], 0.0], dtype=np.float32), u_down_perp)
            if memory is not None and abs(yaw_rad) < math.radians(20.0):
                memory.observe(torso_h_raw / sh_dist_true, hip_dist_raw / sh_dist_true)
    else:
        # Cận cảnh webcam: dùng độ rộng vai thật và trục sống lưng vuông góc vai
        u_down = u_down_perp
        torso_h_raw = est_torso
        hip_dist_raw = est_hip

    # Trực chuẩn hóa u_fwd hướng về phía camera (+Z)
    u_fwd = _normalize(np.cross(u_right, u_down), np.array([0.0, 0.0, 1.0]))
    if u_fwd[2] < 0:
        u_fwd = -u_fwd
    # Bảo đảm u_right trực giao hoàn toàn với u_down và u_fwd
    u_right = _normalize(np.cross(u_down, u_fwd), u_right)
    if u_right[0] < 0:
        u_right = -u_right

    body_w = sh_dist_true * 1.38 * float(adj.width_scale)
    hip_w = max(hip_dist_raw * 1.38, sh_dist_true * 1.16) * float(adj.width_scale)
    cloth_h = torso_h_raw * (1.16 if category != "bottoms" else 1.0) * float(adj.length_scale)

    shift = u_right * (adj.offset_x * body_w + math.sin(yaw_rad) * 0.08 * body_w) + u_down * (adj.offset_y * cloth_h)
    top_origin = sh_mid - u_down * (0.10 * cloth_h) + shift

    # 3. Ma trận xương thân trên & thân dưới
    #    (scale Z cùng tỉ lệ body_w để khối 3D lồng ngực giữ đúng tỷ lệ hình học theo khoảng cách người đứng)
    bone_mats = np.zeros((NUM_BONES, 4, 4), dtype=np.float32)
    bone_mats[BONE_TORSO_TOP] = _make_affine_4x4(
        origin=top_origin,
        x_axis=u_right * body_w,
        y_axis=u_down * cloth_h,
        z_axis=u_fwd * body_w,
    )

    hip_origin = top_origin + u_down * (0.0 * cloth_h)  # cùng gốc y=0 để tránh dịch lệch, chỉ đổi bề rộng hông
    bone_mats[BONE_TORSO_BOT] = _make_affine_4x4(
        origin=hip_origin,
        x_axis=u_right * hip_w,
        y_axis=u_down * cloth_h,
        z_axis=u_fwd * (0.5 * body_w + 0.5 * hip_w),
    )

    # 4. Ma trận xương cánh tay trái / phải (biến dạng từ tư thế nghỉ về tư thế khuỷu/cổ tay thực)
    l_el_key = "right_elbow" if swapped else "left_elbow"
    r_el_key = "left_elbow" if swapped else "right_elbow"
    l_wr_key = "right_wrist" if swapped else "left_wrist"
    r_wr_key = "left_wrist" if swapped else "right_wrist"

    # Độ sâu tay: V1 lấy z tuyệt đối (gốc ở hông) x0.20; V2 lấy z so với vai theo đúng thang MediaPipe
    z_ref = 0.0
    if arm_depth_relative:
        zs = [float(pose.landmarks_3d[k][2]) for k in ("left_shoulder", "right_shoulder") if k in pose.landmarks_3d]
        z_ref = float(np.mean(zs)) if zs else 0.0
    el_clip = body_w * (0.35 if not arm_depth_relative else 0.90)
    wr_clip = body_w * (0.40 if not arm_depth_relative else 0.90)

    def _arm_z(z_mp: float, clip: float) -> float:
        return float(np.clip(-(z_mp - z_ref) * arm_depth_scale, -clip, clip))

    def _build_arm_bones(side: float, el_key: str, wr_key: str) -> tuple[np.ndarray, np.ndarray]:
        rest_sh = np.array([side * 0.42, 0.23, 0.0], dtype=np.float32)
        rest_dir = _normalize(np.array([side * 0.42, 0.91, 0.0], dtype=np.float32), np.array([0.0, 1.0, 0.0]))
        rest_up = np.array([-side * rest_dir[1], abs(rest_dir[0]), 0.0], dtype=np.float32)
        if rest_up[1] > 0:
            rest_up = -rest_up
        rest_up = _normalize(rest_up, np.array([0.0, -1.0, 0.0]))
        rest_fwd = np.array([0.0, 0.0, 1.0], dtype=np.float32)

        # Vị trí khớp vai trên khung hình thực
        sh_world = (bone_mats[BONE_TORSO_TOP] @ np.array([rest_sh[0], rest_sh[1], rest_sh[2], 1.0], dtype=np.float32))[:3]

        el_conf = pose.confidences.get(el_key, 0.0)
        wr_conf = pose.confidences.get(wr_key, 0.0)
        el_pt = (
            np.array(pose.landmarks_3d[el_key], dtype=np.float32)
            if (el_conf >= 0.28 and el_key in pose.landmarks_3d)
            else None
        )
        wr_pt = (
            np.array(pose.landmarks_3d[wr_key], dtype=np.float32)
            if (wr_conf >= 0.25 and wr_key in pose.landmarks_3d)
            else None
        )

        # Trục cánh tay trên thực tế (kẹp z nhẹ để tránh cánh tay bị co dẹt khi giơ về phía cam)
        if el_pt is not None:
            el_world = np.array([el_pt[0], el_pt[1], _arm_z(float(el_pt[2]), el_clip)], dtype=np.float32) + shift
            upper_vec = el_world - sh_world
            upper_len = float(np.linalg.norm(upper_vec))
            if upper_len < body_w * 0.22:
                upper_dir = _normalize(u_right * (side * 0.42) + u_down * 0.91, u_down)
                upper_len = cloth_h * 0.45
            else:
                upper_dir = upper_vec / upper_len
        else:
            upper_dir = _normalize(u_right * (side * 0.42) + u_down * 0.91, u_down)
            upper_len = cloth_h * 0.45
            el_world = sh_world + upper_dir * upper_len

        # Tính trực giao (arm_up_w, arm_fwd_w) ổn định quanh upper_dir
        arm_fwd_w = _normalize(u_fwd - float(np.dot(u_fwd, upper_dir)) * upper_dir, u_fwd)
        arm_up_w = _normalize(np.cross(upper_dir, arm_fwd_w) * (-side), -u_down)
        if float(np.dot(arm_up_w, -u_down)) < -0.15:
            arm_up_w = -arm_up_w

        # Xây dựng ma trận đổi cơ sở từ không gian nghỉ của tay -> không gian thế giới
        scale_arm_len = float(np.clip(upper_len / 0.45, body_w * 0.65, cloth_h * 1.25))
        scale_arm_rad = body_w * 0.92

        R_rest = np.column_stack([rest_dir, rest_up, rest_fwd]).astype(np.float32)
        R_world_up = np.column_stack([upper_dir * scale_arm_len, arm_up_w * scale_arm_rad, arm_fwd_w * scale_arm_rad]).astype(np.float32)
        A_up = R_world_up @ R_rest.T
        m_up = np.eye(4, dtype=np.float32)
        m_up[:3, :3] = A_up
        m_up[:3, 3] = sh_world - A_up @ rest_sh

        # Cẳng tay (từ khuỷu tay -> cổ tay cho áo tay dài)
        rest_elbow = rest_sh + rest_dir * 0.45
        if wr_pt is not None:
            wr_world = np.array([wr_pt[0], wr_pt[1], _arm_z(float(wr_pt[2]), wr_clip)], dtype=np.float32) + shift
            lower_vec = wr_world - el_world
            lower_len = float(np.linalg.norm(lower_vec))
            if lower_len < body_w * 0.20:
                lower_dir = upper_dir
                lower_len = upper_len * 0.92
            else:
                lower_dir = lower_vec / lower_len
        else:
            lower_dir = upper_dir
            lower_len = upper_len * 0.92

        lo_fwd_w = _normalize(u_fwd - float(np.dot(u_fwd, lower_dir)) * lower_dir, arm_fwd_w)
        lo_up_w = _normalize(np.cross(lower_dir, lo_fwd_w) * (-side), arm_up_w)
        if float(np.dot(lo_up_w, arm_up_w)) < 0.0:
            lo_up_w = -lo_up_w

        scale_lo_len = float(np.clip(lower_len / 0.45, body_w * 0.60, cloth_h * 1.20))
        R_world_lo = np.column_stack([lower_dir * scale_lo_len, lo_up_w * scale_arm_rad, lo_fwd_w * scale_arm_rad]).astype(np.float32)
        A_lo = R_world_lo @ R_rest.T
        m_lo = np.eye(4, dtype=np.float32)
        m_lo[:3, :3] = A_lo
        m_lo[:3, 3] = el_world - A_lo @ rest_elbow

        return m_up, m_lo

    bone_mats[BONE_ARM_L_UP], bone_mats[BONE_ARM_L_LO] = _build_arm_bones(-1.0, l_el_key, l_wr_key)
    bone_mats[BONE_ARM_R_UP], bone_mats[BONE_ARM_R_LO] = _build_arm_bones(+1.0, r_el_key, r_wr_key)

    # 5. Hình trụ che khuất vùng cổ & cằm (Z-buffer occluder)
    neck_center = top_origin - u_down * (0.01 * cloth_h)
    neck_radius = body_w * 0.172
    neck_height = cloth_h * 0.30
    if "nose" in pose.landmarks and pose.confidences.get("nose", 0.0) >= 0.35:
        nose_2d = np.array(pose.landmarks["nose"], dtype=np.float32)
        head_dist = float(np.linalg.norm(sh_mid_2d - nose_2d))
        if head_dist > body_w * 0.25:
            neck_height = min(cloth_h * 0.44, head_dist * 0.72)

    # Niềm tin của rig về mốc cơ thể (không gồm độ lệch áo cố ý: thanh trượt và bù yaw)
    a_sh_l = sh_mid - u_right * (0.5 * sh_dist_true)
    a_sh_r = sh_mid + u_right * (0.5 * sh_dist_true)
    a_hip = sh_mid + u_down * torso_h_raw
    anchors = {
        "sh_l": (float(a_sh_l[0]), float(a_sh_l[1])),
        "sh_r": (float(a_sh_r[0]), float(a_sh_r[1])),
        "hip_c": (float(a_hip[0]), float(a_hip[1])),
    }

    return BodyRig3D(
        bone_matrices=bone_mats,
        neck_center_3d=neck_center,
        neck_axis_down=u_down,
        neck_radius_px=neck_radius,
        neck_height_px=neck_height,
        torso_width_px=body_w,
        torso_height_px=cloth_h,
        yaw_deg=round(math.degrees(yaw_rad), 1),
        roll_deg=round(math.degrees(roll_rad), 1),
        hips_estimated=hips_estimated,
        neck_axis_right=u_right,
        neck_axis_fwd=u_fwd,
        anchors=anchors,
        shoulder_width_px=float(sh_dist_true),
    )


def skin_garment_mesh_3d(
    mesh: GarmentMesh3D,
    rig: BodyRig3D,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply vectorized Linear Blend Skinning (LBS) and compute smooth 3D vertex normals.

    Returns `(world_vertices (V, 3) float32, vertex_normals (V, 3) float32)`.
    """
    v_count = mesh.vertices.shape[0]
    v_hom = np.concatenate([mesh.vertices, np.ones((v_count, 1), dtype=np.float32)], axis=1)  # (V, 4)

    # Biến đổi tất cả đỉnh qua 6 xương: (6, V, 3) -> cộng trọng số LBS (V, 3)
    # einsum cực nhanh (~0.4 ms cho 900 đỉnh trên CPU)
    transformed_per_bone = np.einsum("bij,vj->bvi", rig.bone_matrices[:, :3, :], v_hom)  # (6, V, 3)
    world_verts = np.einsum("vb,bvi->vi", mesh.bone_weights, transformed_per_bone).astype(np.float32)

    # Tính vector pháp tuyến mượt trên từng đỉnh hướng RA NGOÀI bề mặt áo
    p0 = world_verts[mesh.indices[:, 0]]
    p1 = world_verts[mesh.indices[:, 1]]
    p2 = world_verts[mesh.indices[:, 2]]
    # Hệ (X phải, Y xuống, Z hướng về camera): với winding (i0, i1, i2) CCW trên màn hình,
    # pháp tuyến hướng ra ngoài (+Z ở ngực trước) bằng cross(p2 - p0, p1 - p0)
    face_normals = np.cross(p2 - p0, p1 - p0)

    vert_normals = np.zeros_like(world_verts)
    np.add.at(vert_normals, mesh.indices[:, 0], face_normals)
    np.add.at(vert_normals, mesh.indices[:, 1], face_normals)
    np.add.at(vert_normals, mesh.indices[:, 2], face_normals)

    norms = np.linalg.norm(vert_normals, axis=1, keepdims=True)
    vert_normals = np.divide(vert_normals, np.maximum(norms, 1e-6), out=np.zeros_like(vert_normals))
    return world_verts, vert_normals
