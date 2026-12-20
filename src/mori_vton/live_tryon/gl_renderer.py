"""GPU Offscreen 3D Garment Renderer powered by ModernGL (MIT license, OpenGL 3.3 Core).

Pipeline render 3 pass siêu nhanh trên RTX 3060 (~1.5 - 3.0 ms/frame ở 1280×720):
1. Depth-Only Occluder Pass: vẽ hình trụ 3D cổ + cằm vào Z-buffer (color_mask=False) để cổ áo
   phía sau tự bị che bởi cổ thật và cổ áo trước ôm gọn quanh cổ không đè lên cằm.
2. Shaded 3D Cloth Pass: vẽ lưới 3D áo với UV texture flat-lay, đổ bóng Directional + Ambient +
   Fresnel nhẹ (chống áo đen bị bệt khối), mặt trong cổ áo tự tối màu tạo chiều sâu 3D.
3. Optional Debug Wireframe Pass: vẽ lưới tam giác 3D (xanh ngọc) + vòng cổ occluder (vàng hổ phách)
   khi bật tùy chọn "Hiện lưới 3D (Debug Wireframe)".
"""

from __future__ import annotations

import time
from typing import Any, Callable

import cv2
import numpy as np

from .garment_mesh import (
    BodyRig3D,
    Live3DAdjustments,
    build_neck_occluder_mesh,
    skin_garment_mesh_3d,
)
from .uv_mapper import PreparedGarment3D

_OCCLUDER_VS = """
#version 330
in vec3 in_pos;
uniform vec2 u_frame_size;
uniform float u_z_scale;
void main() {
    float nx = (in_pos.x / u_frame_size.x) * 2.0 - 1.0;
    float ny = 1.0 - (in_pos.y / u_frame_size.y) * 2.0;
    float nz = -in_pos.z / u_z_scale;
    gl_Position = vec4(nx, ny, nz, 1.0);
}
"""

_OCCLUDER_FS = """
#version 330
out vec4 fragColor;
void main() {
    fragColor = vec4(0.0);
}
"""

_CLOTH_VS = """
#version 330
in vec3 in_pos;
in vec3 in_norm;
in vec2 in_uv;

uniform vec2 u_frame_size;
uniform float u_z_scale;

out vec3 v_norm;
out vec2 v_uv;

void main() {
    float nx = (in_pos.x / u_frame_size.x) * 2.0 - 1.0;
    float ny = 1.0 - (in_pos.y / u_frame_size.y) * 2.0;
    float nz = -in_pos.z / u_z_scale;
    gl_Position = vec4(nx, ny, nz, 1.0);
    v_norm = in_norm;
    v_uv = in_uv;
}
"""

_CLOTH_FS = """
#version 330
in vec3 v_norm;
in vec2 v_uv;

uniform sampler2D u_tex;
uniform vec3 u_light_dir;
uniform float u_scene_gain;
uniform vec3 u_scene_tint;
uniform float u_dark_boost;

out vec4 fragColor;

void main() {
    vec4 tex = texture(u_tex, v_uv);
    if (tex.a < 0.08) {
        discard;
    }

    vec3 n = normalize(v_norm);
    vec3 l = normalize(u_light_dir);
    vec3 color;

    if (!gl_FrontFacing) {
        // Mặt trong lỗ cổ áo / mặt sau ống tay: tối màu tự nhiên tạo chiều sâu 3D
        n = -n;
        float back_diff = max(dot(n, l), 0.0);
        color = tex.rgb * (0.34 + 0.14 * back_diff);
    } else {
        // Wrap-diffuse mềm + chiều sâu cong lồng ngực 3D + Fresnel nhẹ cho áo tối màu
        float ndotl = dot(n, l);
        float wrap_diff = clamp((ndotl + 0.36) / 1.36, 0.0, 1.0);
        float side_ao = 0.78 + 0.22 * clamp(n.z, 0.0, 1.0);
        float rim = pow(1.0 - clamp(n.z, 0.0, 1.0), 2.3);
        float shade = (0.46 + 0.60 * wrap_diff) * side_ao;
        vec3 base_lit = tex.rgb * shade;
        // Nâng sáng viền khối nhẹ giúp áo đen/than chì hiện rõ độ cong ngực & vai
        vec3 rim_lift = vec3(0.05 + 0.055 * u_dark_boost) * rim * (0.35 + 0.65 * wrap_diff);
        color = base_lit + rim_lift;
    }

    color = color * u_scene_gain * u_scene_tint;
    fragColor = vec4(clamp(color, 0.0, 1.0), tex.a);
}
"""

_WIRE_VS = """
#version 330
in vec3 in_pos;
uniform vec2 u_frame_size;
uniform float u_z_scale;
uniform float u_z_bias;
void main() {
    float nx = (in_pos.x / u_frame_size.x) * 2.0 - 1.0;
    float ny = 1.0 - (in_pos.y / u_frame_size.y) * 2.0;
    float nz = (-in_pos.z / u_z_scale) + u_z_bias;
    gl_Position = vec4(nx, ny, nz, 1.0);
}
"""

_WIRE_FS = """
#version 330
uniform vec4 u_color;
out vec4 fragColor;
void main() {
    fragColor = u_color;
}
"""


def composite_layer(
    frame_bgr: np.ndarray,
    roi: tuple[int, int, int, int],
    rgba: np.ndarray,
    *,
    soften: bool = True,
    sigma: float = 0.6,
    premultiplied: bool = True,
    carve: Callable[[np.ndarray], np.ndarray] | None = None,
    fade: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Alpha-composite an RGBA garment layer (ROI-local, straight alpha) onto a copy of `frame_bgr`.

    Làm mềm biên 1 px bằng alpha nhân trước (premultiplied): màu biên không bị kéo về đen như khi chỉ
    làm mờ alpha (cách của V1, giữ lại khi `premultiplied=False`). `carve` nhận alpha float [0,1] của
    ROI và trả alpha đã khoét (che khuất tay). Returns `(out_bgr, alpha_roi float32)`.
    """
    color_bgr = cv2.cvtColor(np.ascontiguousarray(rgba), cv2.COLOR_RGBA2BGR)
    alpha8 = np.ascontiguousarray(rgba[:, :, 3])
    return composite_bgr_alpha(
        frame_bgr, roi, color_bgr, alpha8, soften=soften, sigma=sigma, premultiplied=premultiplied, carve=carve, fade=fade
    )


def composite_bgr_alpha(
    frame_bgr: np.ndarray,
    roi: tuple[int, int, int, int],
    color_bgr: np.ndarray,
    alpha8: np.ndarray,
    *,
    soften: bool = True,
    sigma: float = 0.6,
    premultiplied: bool = True,
    carve: Callable[[np.ndarray], np.ndarray] | None = None,
    fade: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Same as `composite_layer` for a BGR color layer + uint8 alpha (all saturating uint8 OpenCV ops).

    Ghép theo công thức premultiplied `out = C*a + bg*(1-a)` tính bằng phép nhân có làm tròn của OpenCV:
    pixel có alpha 0 giữ nguyên ảnh camera, pixel alpha 1 lấy đúng màu áo. `carve` nhận và trả mặt nạ
    giữ lại uint8 (255 = giữ) của ROI.
    """
    x0, y0, x1, y1 = roi

    def _rep3(m: np.ndarray) -> np.ndarray:
        return cv2.merge([m, m, m])

    if soften:
        alpha_s = cv2.GaussianBlur(alpha8, (3, 3), sigmaX=sigma)
        if premultiplied:
            pre = cv2.GaussianBlur(cv2.multiply(color_bgr, _rep3(alpha8), scale=1.0 / 255.0), (3, 3), sigmaX=sigma)
        else:
            pre = cv2.multiply(color_bgr, _rep3(alpha_s), scale=1.0 / 255.0)
    else:
        alpha_s = alpha8
        pre = cv2.multiply(color_bgr, _rep3(alpha8), scale=1.0 / 255.0)
    if carve is not None:
        keep = carve(np.full(alpha_s.shape, 255, dtype=np.uint8))
        alpha_s = cv2.multiply(alpha_s, keep, scale=1.0 / 255.0)
        pre = cv2.multiply(pre, _rep3(keep), scale=1.0 / 255.0)
    if fade < 1.0:
        f = float(max(0.0, fade))
        alpha_s = cv2.convertScaleAbs(alpha_s, alpha=f)
        pre = cv2.convertScaleAbs(pre, alpha=f)
    out = frame_bgr.copy()
    bg = out[y0:y1, x0:x1]
    inv = cv2.subtract(np.full(alpha_s.shape, 255, dtype=np.uint8), alpha_s)
    out[y0:y1, x0:x1] = cv2.add(pre, cv2.multiply(bg, _rep3(inv), scale=1.0 / 255.0))
    return out, alpha_s.astype(np.float32) * (1.0 / 255.0)


def _estimate_scene_lighting(
    frame_bgr: np.ndarray,
    roi_x0: int,
    roi_y0: int,
    roi_x1: int,
    roi_y1: int,
    garment_mean_lum: float,
) -> tuple[float, tuple[float, float, float]]:
    """Estimate gentle ambient gain & RGB tint from the person's torso/neck camera neighborhood."""
    fh, fw = frame_bgr.shape[:2]
    # Lấy dải ảnh xung quanh vùng vai/ngực trên (không làm sai lệch màu áo khi áo chưa dán)
    sx0 = max(0, roi_x0)
    sx1 = min(fw, roi_x1)
    sy0 = max(0, roi_y0 - 20)
    sy1 = min(fh, roi_y0 + max(24, (roi_y1 - roi_y0) // 2))
    patch = frame_bgr[sy0:sy1:4, sx0:sx1:4]
    if patch.size < 48:
        return 1.0, (1.0, 1.0, 1.0)

    mean_bgr = patch.reshape(-1, 3).mean(axis=0).astype(np.float32)
    mean_rgb = mean_bgr[::-1]
    lum = float(0.299 * mean_rgb[0] + 0.587 * mean_rgb[1] + 0.114 * mean_rgb[2])
    lum_ratio = float(np.clip(lum / 132.0, 0.72, 1.30))
    gain = 1.0 + 0.45 * (lum_ratio - 1.0)
    if garment_mean_lum < 55.0:
        gain = min(gain, 1.12)

    norm_rgb = mean_rgb / max(1.0, lum)
    tint = tuple(float(np.clip(1.0 + 0.16 * (c - 1.0), 0.90, 1.10)) for c in norm_rgb)
    return gain, (tint[0], tint[1], tint[2])


class ModernGLGarmentRenderer:
    """Thread-affine offscreen ModernGL 3D garment renderer (create/use/release on same thread)."""

    def __init__(self) -> None:
        self._ctx: Any = None
        self._prog_occ: Any = None
        self._prog_cloth: Any = None
        self._prog_wire: Any = None
        self._fbo: Any = None
        self._fbo_size: tuple[int, int] = (0, 0)

        self._tex_gl: Any = None
        self._tex_key: int | None = None

        self._cloth_vbo: Any = None
        self._cloth_ibo: Any = None
        self._cloth_vao: Any = None
        self._cloth_wire_vao: Any = None
        self._cloth_vert_cap: int = 0
        self._cloth_idx_key: int | None = None

        self._occ_vbo: Any = None
        self._occ_ibo: Any = None
        self._occ_vao: Any = None
        self._occ_wire_vao: Any = None
        self._occ_vert_cap: int = 0
        self._occ_idx_count: int = 0

        self.renderer_name: str = "Uninitialized"

    def _ensure_context(self) -> None:
        if self._ctx is not None:
            return
        import moderngl

        self._ctx = moderngl.create_standalone_context()
        self.renderer_name = str(self._ctx.info.get("GL_RENDERER", "ModernGL"))
        self._prog_occ = self._ctx.program(vertex_shader=_OCCLUDER_VS, fragment_shader=_OCCLUDER_FS)
        self._prog_cloth = self._ctx.program(vertex_shader=_CLOTH_VS, fragment_shader=_CLOTH_FS)
        self._prog_wire = self._ctx.program(vertex_shader=_WIRE_VS, fragment_shader=_WIRE_FS)
        self._prog_cloth["u_light_dir"].value = (0.20, -0.34, 0.92)
        self._prog_cloth["u_tex"].value = 0

    def _ensure_fbo(self, width: int, height: int) -> None:
        if self._fbo is not None and self._fbo_size == (width, height):
            return
        if self._fbo is not None:
            self._fbo.release()
            self._fbo = None
        self._fbo = self._ctx.simple_framebuffer((width, height), components=4)
        self._fbo_size = (width, height)

    def _ensure_texture(self, garment: PreparedGarment3D) -> None:
        key = id(garment.atlas_rgba)
        if self._tex_gl is not None and self._tex_key == key:
            return
        if self._tex_gl is not None:
            self._tex_gl.release()
        ah, aw = garment.atlas_rgba.shape[:2]
        tex = self._ctx.texture((aw, ah), 4, garment.atlas_rgba.tobytes())
        tex.build_mipmaps()
        tex.filter = (self._ctx.LINEAR_MIPMAP_LINEAR, self._ctx.LINEAR)
        tex.repeat_x = False
        tex.repeat_y = False
        self._tex_gl = tex
        self._tex_key = key

    def _upload_cloth_buffers(
        self,
        world_verts: np.ndarray,
        vert_normals: np.ndarray,
        uvs: np.ndarray,
        indices: np.ndarray,
    ) -> None:
        v_count = world_verts.shape[0]
        interleaved = np.empty((v_count, 8), dtype=np.float32)
        interleaved[:, 0:3] = world_verts
        interleaved[:, 3:6] = vert_normals
        interleaved[:, 6:8] = uvs
        raw_v = interleaved.tobytes()

        idx_key = id(indices)
        rebuild_vao = False

        if self._cloth_vbo is None or v_count > self._cloth_vert_cap:
            if self._cloth_vbo is not None:
                self._cloth_vbo.release()
            self._cloth_vbo = self._ctx.buffer(reserve=max(len(raw_v), 1024))
            self._cloth_vert_cap = v_count
            rebuild_vao = True
        self._cloth_vbo.write(raw_v)

        if self._cloth_ibo is None or self._cloth_idx_key != idx_key:
            if self._cloth_ibo is not None:
                self._cloth_ibo.release()
            self._cloth_ibo = self._ctx.buffer(np.ascontiguousarray(indices, dtype=np.uint32).tobytes())
            self._cloth_idx_key = idx_key
            rebuild_vao = True

        if rebuild_vao or self._cloth_vao is None:
            if self._cloth_vao is not None:
                self._cloth_vao.release()
            if self._cloth_wire_vao is not None:
                self._cloth_wire_vao.release()
            self._cloth_vao = self._ctx.vertex_array(
                self._prog_cloth,
                [(self._cloth_vbo, "3f 3f 2f", "in_pos", "in_norm", "in_uv")],
                index_buffer=self._cloth_ibo,
            )
            self._cloth_wire_vao = self._ctx.vertex_array(
                self._prog_wire,
                [(self._cloth_vbo, "3f 20x", "in_pos")],
                index_buffer=self._cloth_ibo,
            )

    def _upload_occluder_buffers(self, occ_verts: np.ndarray, occ_indices: np.ndarray) -> None:
        v_count = occ_verts.shape[0]
        raw_v = np.ascontiguousarray(occ_verts, dtype=np.float32).tobytes()
        rebuild = False

        if self._occ_vbo is None or v_count > self._occ_vert_cap:
            if self._occ_vbo is not None:
                self._occ_vbo.release()
            self._occ_vbo = self._ctx.buffer(reserve=max(len(raw_v), 256))
            self._occ_vert_cap = v_count
            rebuild = True
        self._occ_vbo.write(raw_v)

        idx_len = occ_indices.size
        if self._occ_ibo is None or self._occ_idx_count != idx_len:
            if self._occ_ibo is not None:
                self._occ_ibo.release()
            self._occ_ibo = self._ctx.buffer(np.ascontiguousarray(occ_indices, dtype=np.uint32).tobytes())
            self._occ_idx_count = idx_len
            rebuild = True

        if rebuild or self._occ_vao is None:
            if self._occ_vao is not None:
                self._occ_vao.release()
            if self._occ_wire_vao is not None:
                self._occ_wire_vao.release()
            self._occ_vao = self._ctx.vertex_array(
                self._prog_occ,
                [(self._occ_vbo, "3f", "in_pos")],
                index_buffer=self._occ_ibo,
            )
            self._occ_wire_vao = self._ctx.vertex_array(
                self._prog_wire,
                [(self._occ_vbo, "3f", "in_pos")],
                index_buffer=self._occ_ibo,
            )

    def render_and_composite(
        self,
        frame_bgr: np.ndarray,
        garment: PreparedGarment3D,
        rig: BodyRig3D,
        adjustments: Live3DAdjustments | None = None,
    ) -> tuple[np.ndarray, float, bool]:
        """Skin the 3D garment, render on the GPU via ModernGL, and composite onto `frame_bgr`.

        Returns `(composited_bgr, render_ms, applied)`.
        """
        t0 = time.perf_counter()
        adj = adjustments or Live3DAdjustments()
        layer = self.render_layer(frame_bgr, garment, rig, adj)
        if layer is None:
            return frame_bgr, (time.perf_counter() - t0) * 1000.0, False
        roi, rgba = layer
        out, _alpha = composite_layer(frame_bgr, roi, rgba, soften=not adj.show_wireframe)
        return out, (time.perf_counter() - t0) * 1000.0, True

    def render_layer(
        self,
        frame_bgr: np.ndarray,
        garment: PreparedGarment3D,
        rig: BodyRig3D,
        adjustments: Live3DAdjustments | None = None,
        *,
        scene_gain: float | None = None,
        scene_tint: tuple[float, float, float] | None = None,
    ) -> tuple[tuple[int, int, int, int], np.ndarray] | None:
        """Render the garment layer only. Returns `((x0, y0, x1, y1), rgba_roi uint8)` or None.

        `scene_gain`/`scene_tint` cho phép pipeline truyền ánh sáng đã lọc theo thời gian; bỏ trống thì
        ước lượng ngay trên khung như V1 (khi bật `enable_lighting_match`).
        """
        adj = adjustments or Live3DAdjustments()
        fh, fw = frame_bgr.shape[:2]

        # 1. Biến dạng 3D Linear Blend Skinning + pháp tuyến mượt trên NumPy (~0.5 ms)
        world_verts, vert_normals = skin_garment_mesh_3d(garment.mesh, rig)

        # Tìm ROI nhỏ gọn bao trọn lưới áo trên màn hình để chỉ đọc phần cần thiết từ GPU
        roi_x0 = max(0, int(np.floor(world_verts[:, 0].min())) - 6)
        roi_y0 = max(0, int(np.floor(world_verts[:, 1].min())) - 6)
        roi_x1 = min(fw, int(np.ceil(world_verts[:, 0].max())) + 7)
        roi_y1 = min(fh, int(np.ceil(world_verts[:, 1].max())) + 7)
        rw, rh = roi_x1 - roi_x0, roi_y1 - roi_y0
        if rw < 8 or rh < 8:
            return None

        # 2. Khởi tạo GPU context / FBO / Texture & đẩy buffer đỉnh
        self._ensure_context()
        self._ensure_fbo(fw, fh)
        self._ensure_texture(garment)
        self._upload_cloth_buffers(world_verts, vert_normals, garment.mesh.uvs, garment.mesh.indices)

        occ_verts, occ_indices = build_neck_occluder_mesh(
            rig.neck_center_3d,
            rig.neck_axis_down,
            rig.neck_radius_px,
            rig.neck_height_px,
            axis_right=rig.neck_axis_right,
            axis_fwd=rig.neck_axis_fwd,
        )
        self._upload_occluder_buffers(occ_verts, occ_indices)

        # Ước lượng ánh sáng môi trường nhẹ
        if not adj.enable_lighting_match:
            scene_gain, scene_tint = 1.0, (1.0, 1.0, 1.0)
        elif scene_gain is None or scene_tint is None:
            scene_gain, scene_tint = _estimate_scene_lighting(
                frame_bgr, roi_x0, roi_y0, roi_x1, roi_y1, garment.mean_luminance
            )
        dark_boost = float(np.clip((90.0 - garment.mean_luminance) / 70.0, 0.0, 1.0))

        # 3. Render 3 pass trên GPU với Hardware Z-Buffer
        import moderngl

        z_scale = float(max(fw, fh) * 1.6)
        self._fbo.use()
        self._ctx.viewport = (0, 0, fw, fh)
        self._ctx.enable(moderngl.DEPTH_TEST)
        self._ctx.disable(moderngl.CULL_FACE)  # Giữ 2 mặt để lỗ cổ áo hiện rõ mặt trong tối màu
        self._ctx.disable(moderngl.BLEND)
        self._ctx.wireframe = False
        self._ctx.color_mask = (True, True, True, True)
        self._ctx.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)

        # Pass 1: Ghi hình trụ cổ + cằm vào Depth Buffer (chặn viền cổ sau & cằm)
        if garment.category != "bottoms":
            self._ctx.color_mask = (False, False, False, False)
            self._prog_occ["u_frame_size"].value = (float(fw), float(fh))
            self._prog_occ["u_z_scale"].value = z_scale
            self._occ_vao.render(moderngl.TRIANGLES)
            self._ctx.color_mask = (True, True, True, True)

        # Pass 2: Vẽ bề mặt áo 3D có UV Texture & Shading
        self._tex_gl.use(location=0)
        self._prog_cloth["u_frame_size"].value = (float(fw), float(fh))
        self._prog_cloth["u_z_scale"].value = z_scale
        self._prog_cloth["u_scene_gain"].value = float(scene_gain)
        self._prog_cloth["u_scene_tint"].value = scene_tint
        self._prog_cloth["u_dark_boost"].value = dark_boost
        self._cloth_vao.render(moderngl.TRIANGLES)

        # Pass 3: Tùy chọn vẽ lưới Debug Wireframe 3D (xanh ngọc cho áo + vàng cho cổ occluder)
        if adj.show_wireframe:
            self._ctx.wireframe = True
            self._ctx.enable(moderngl.BLEND)
            self._ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
            self._prog_wire["u_frame_size"].value = (float(fw), float(fh))
            self._prog_wire["u_z_scale"].value = z_scale
            self._prog_wire["u_z_bias"].value = -0.0025
            self._prog_wire["u_color"].value = (0.16, 0.98, 0.62, 0.85)
            self._cloth_wire_vao.render(moderngl.TRIANGLES)
            if garment.category != "bottoms":
                self._prog_wire["u_z_bias"].value = -0.0035
                self._prog_wire["u_color"].value = (1.0, 0.72, 0.18, 0.55)
                self._occ_wire_vao.render(moderngl.TRIANGLES)
            self._ctx.wireframe = False
            self._ctx.disable(moderngl.BLEND)

        # 4. Đọc đúng ROI nhỏ gọn từ GPU (gốc OpenGL ở góc dưới trái -> đảo trục Y bằng [::-1])
        gl_y0 = fh - roi_y1
        raw_bytes = self._fbo.read(viewport=(roi_x0, gl_y0, rw, rh), components=4)
        roi_rgba = np.frombuffer(raw_bytes, dtype=np.uint8).reshape((rh, rw, 4))[::-1]

        if int(roi_rgba[:, :, 3].max()) < 10:
            return None
        return (roi_x0, roi_y0, roi_x1, roi_y1), roi_rgba

    def close(self) -> None:
        for attr in (
            "_cloth_vao",
            "_cloth_wire_vao",
            "_cloth_vbo",
            "_cloth_ibo",
            "_occ_vao",
            "_occ_wire_vao",
            "_occ_vbo",
            "_occ_ibo",
            "_tex_gl",
            "_fbo",
            "_prog_occ",
            "_prog_cloth",
            "_prog_wire",
            "_ctx",
        ):
            obj = getattr(self, attr, None)
            if obj is not None:
                try:
                    obj.release()
                except Exception:
                    pass
                setattr(self, attr, None)
        self._tex_key = None
        self._cloth_idx_key = None
        self._fbo_size = (0, 0)
