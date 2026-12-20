"""Real-time 3D Camera Live Virtual Try-On module (Apache-2.0 / MIT safe, GPU ModernGL).

Tách biệt hoàn toàn với FASHN VTON 1.5 (chỉ chạy ảnh tĩnh HD):
- MediaPipe PoseLandmarker Lite (Apache-2.0, CPU XNNPACK, 3D `world_landmarks`)
- V2: bộ lọc landmark bền vững (One-Euro bất biến tỉ lệ, cổng ngoại lai, sửa tráo trái/phải,
  lọc riêng chiều rộng vai) — `smoothing.RobustPoseFilter`
- Lưới 3D áo thun có khối thật + Linear Blend Skinning 6 xương (`garment_mesh.py`, thuần NumPy),
  V2 học tỉ lệ thân của người dùng để ngoại suy hông khi ngồi sát webcam
- Tự động tách nền & ánh xạ UV Atlas 3D từ ảnh áo 2D `flat-lay` (`uv_mapper.py`)
- Render 3D offscreen GPU bằng ModernGL (`gl_renderer.py`, MIT) với Z-buffer che cổ/cằm,
  đổ bóng khối thích nghi ánh sáng camera & chế độ Debug Wireframe 3D
- V2: che khuất cẳng tay/bàn tay theo kiểu tay áo (`occlusion.py`), giữ áo khi detector rớt khung,
  quần/váy qua lưới 2D, cân sáng lọc theo thời gian
- CameraLiveWorker 2 luồng pipelined (`CAP_MSMF` + queue maxsize=1) giúp UI luôn mượt.

Đo bằng LiveBench-4100 (`bench/live`, xem `docs/livebench.md`).
"""

from .camera_worker import CameraLiveWorker, LiveConfig, LiveFramePacket, LiveResult, LiveTryOnPipeline
from .garment_mesh import (
    BodyProportionMemory,
    BodyRig3D,
    GarmentMesh3D,
    Live3DAdjustments,
    build_bottoms_garment_mesh_3d,
    build_neck_occluder_mesh,
    build_top_garment_mesh_3d,
    estimate_body_rig_3d,
    skin_garment_mesh_3d,
)
from .garment_prep import PreparedGarment, extract_flatlay_rgba, prepare_flatlay_garment
from .gl_renderer import ModernGLGarmentRenderer, composite_layer
from .occlusion import LimbSegment, carve_alpha, limb_segments
from .pose_tracker import (
    BLAZEPOSE_INDICES,
    POSE_MODEL_FILENAME,
    MediaPipePoseTracker,
    PoseFrame,
    ensure_pose_landmarker_model,
    resolve_pose_landmarker_model,
)
from .smoothing import OneEuroFilter1D, PoseLandmarkSmoother, RobustFilterConfig, RobustPoseFilter, ScaledOneEuro
from .uv_mapper import PreparedGarment3D, build_uv_texture_atlas
from .warper import LiveAdjustments, body_anchors_2d, warp_and_blend_garment, warp_garment_layer

__all__ = [
    "BLAZEPOSE_INDICES",
    "POSE_MODEL_FILENAME",
    "BodyProportionMemory",
    "BodyRig3D",
    "CameraLiveWorker",
    "GarmentMesh3D",
    "LimbSegment",
    "Live3DAdjustments",
    "LiveAdjustments",
    "LiveConfig",
    "LiveFramePacket",
    "LiveResult",
    "LiveTryOnPipeline",
    "MediaPipePoseTracker",
    "ModernGLGarmentRenderer",
    "OneEuroFilter1D",
    "PoseFrame",
    "PoseLandmarkSmoother",
    "PreparedGarment",
    "PreparedGarment3D",
    "RobustFilterConfig",
    "RobustPoseFilter",
    "ScaledOneEuro",
    "body_anchors_2d",
    "build_bottoms_garment_mesh_3d",
    "build_neck_occluder_mesh",
    "build_top_garment_mesh_3d",
    "build_uv_texture_atlas",
    "carve_alpha",
    "composite_layer",
    "ensure_pose_landmarker_model",
    "estimate_body_rig_3d",
    "extract_flatlay_rgba",
    "limb_segments",
    "prepare_flatlay_garment",
    "resolve_pose_landmarker_model",
    "skin_garment_mesh_3d",
    "warp_and_blend_garment",
    "warp_garment_layer",
]
