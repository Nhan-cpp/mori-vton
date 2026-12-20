"""Real-time 3D Camera Live Virtual Try-On module (Apache-2.0 / MIT safe, GPU ModernGL).

Tách biệt hoàn toàn với FASHN VTON 1.5 (chỉ chạy ảnh tĩnh HD):
- MediaPipe PoseLandmarker Lite (Apache-2.0, CPU XNNPACK, 3D `world_landmarks`)
- One-Euro 3D Filter chống rung khớp & góc xoay vai (yaw/roll)
- Lưới 3D áo thun có khối thật + Linear Blend Skinning 6 xương (`garment_mesh.py`, thuần NumPy)
- Tự động tách nền & ánh xạ UV Atlas 3D từ ảnh áo 2D `flat-lay` (`uv_mapper.py`)
- Render 3D offscreen GPU bằng ModernGL (`gl_renderer.py`, MIT) với Z-buffer che cổ/cằm,
  đổ bóng khối thích nghi ánh sáng camera & chế độ Debug Wireframe 3D
- CameraLiveWorker 2 luồng pipelined (`CAP_MSMF` + queue maxsize=1) giúp UI luôn mượt.
"""

from .camera_worker import CameraLiveWorker, LiveFramePacket, LiveTryOnPipeline
from .garment_mesh import (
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
from .gl_renderer import ModernGLGarmentRenderer
from .pose_tracker import (
    BLAZEPOSE_INDICES,
    POSE_MODEL_FILENAME,
    MediaPipePoseTracker,
    PoseFrame,
    ensure_pose_landmarker_model,
    resolve_pose_landmarker_model,
)
from .smoothing import OneEuroFilter1D, PoseLandmarkSmoother
from .uv_mapper import PreparedGarment3D, build_uv_texture_atlas
from .warper import LiveAdjustments, warp_and_blend_garment

__all__ = [
    "BLAZEPOSE_INDICES",
    "POSE_MODEL_FILENAME",
    "BodyRig3D",
    "CameraLiveWorker",
    "GarmentMesh3D",
    "Live3DAdjustments",
    "LiveAdjustments",
    "LiveFramePacket",
    "LiveTryOnPipeline",
    "MediaPipePoseTracker",
    "ModernGLGarmentRenderer",
    "OneEuroFilter1D",
    "PoseFrame",
    "PoseLandmarkSmoother",
    "PreparedGarment",
    "PreparedGarment3D",
    "build_bottoms_garment_mesh_3d",
    "build_neck_occluder_mesh",
    "build_top_garment_mesh_3d",
    "build_uv_texture_atlas",
    "ensure_pose_landmarker_model",
    "estimate_body_rig_3d",
    "extract_flatlay_rgba",
    "prepare_flatlay_garment",
    "resolve_pose_landmarker_model",
    "skin_garment_mesh_3d",
    "warp_and_blend_garment",
]
