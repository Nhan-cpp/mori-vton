"""Vendor the V1 live try-on engine byte-for-byte from a pinned commit (hash-verified).

V1 = `src/mori_vton/live_tryon` ở commit `479b5cf` (bản đang chạy trong app trước LiveBench).
Các tệp V1 được chép nguyên văn từ blob git; chỉ `demo_engine.py` là shim chứa đúng hai hàm
thuần (`get_app_root`, `compute_portrait_crop_box`) để V1 không phải nạp torch.

    python -m bench.live.freeze_v1            # tạo lại bench/live/frozen_v1 từ git
    python -m bench.live.freeze_v1 --verify   # chỉ kiểm hash
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

V1_COMMIT = "479b5cf"
REPO_ROOT = Path(__file__).resolve().parents[2]
FROZEN_DIR = Path(__file__).resolve().parent / "frozen_v1"
MANIFEST = FROZEN_DIR / "MANIFEST.json"

VERBATIM_FILES = {
    "live_tryon/__init__.py": "src/mori_vton/live_tryon/__init__.py",
    "live_tryon/camera_worker.py": "src/mori_vton/live_tryon/camera_worker.py",
    "live_tryon/garment_mesh.py": "src/mori_vton/live_tryon/garment_mesh.py",
    "live_tryon/garment_prep.py": "src/mori_vton/live_tryon/garment_prep.py",
    "live_tryon/gl_renderer.py": "src/mori_vton/live_tryon/gl_renderer.py",
    "live_tryon/pose_tracker.py": "src/mori_vton/live_tryon/pose_tracker.py",
    "live_tryon/smoothing.py": "src/mori_vton/live_tryon/smoothing.py",
    "live_tryon/uv_mapper.py": "src/mori_vton/live_tryon/uv_mapper.py",
    "live_tryon/warper.py": "src/mori_vton/live_tryon/warper.py",
    "image_io.py": "src/mori_vton/image_io.py",
}

_SHIM_INIT = '''"""Frozen V1 of `mori_vton.live_tryon` (commit 479b5cf), vendored for LiveBench only."""
'''

_SHIM_DEMO_ENGINE = '''"""Shim for the frozen V1 package: the two pure helpers V1 imports from `demo_engine`.

Both bodies are copied verbatim from `src/mori_vton/demo_engine.py` at commit 479b5cf. The
real module imports torch; V1 only needs these helpers, so the shim keeps benchmark workers light.
"""

from __future__ import annotations

import sys
from pathlib import Path

from .image_io import MODEL_HEIGHT, MODEL_WIDTH


def is_frozen_app() -> bool:
    return bool(getattr(sys, "frozen", False))


def get_app_root() -> Path:
    """Return directory next to .exe when frozen, or repo root when running from source."""
    if is_frozen_app():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[3]


def compute_portrait_crop_box(
    width: int,
    height: int,
    target_ratio: float = MODEL_WIDTH / MODEL_HEIGHT,
) -> tuple[int, int, int, int]:
    """Compute centered 2:3 portrait crop rectangle (x0, y0, x1, y1) inside a camera frame."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Kích thước khung hình không hợp lệ: {width}x{height}")
    current_ratio = width / float(height)
    if current_ratio > target_ratio + 1e-4:
        crop_w = max(2, int(round(height * target_ratio)))
        crop_w = min(crop_w, width)
        x0 = (width - crop_w) // 2
        return (x0, 0, x0 + crop_w, height)
    return (0, 0, width, height)
'''


def git_blob_sha1(data: bytes) -> str:
    """SHA-1 of a git blob object for `data` (LF-normalised like the index)."""
    norm = data.replace(b"\r\n", b"\n")
    header = f"blob {len(norm)}\0".encode("ascii")
    return hashlib.sha1(header + norm).hexdigest()


def _git(*args: str) -> bytes:
    return subprocess.run(["git", "-C", str(REPO_ROOT), *args], check=True, capture_output=True).stdout


def freeze() -> dict[str, object]:
    FROZEN_DIR.mkdir(parents=True, exist_ok=True)
    (FROZEN_DIR / "live_tryon").mkdir(exist_ok=True)
    files: dict[str, dict[str, str]] = {}
    for rel_dst, src_path in VERBATIM_FILES.items():
        blob_id = _git("rev-parse", f"{V1_COMMIT}:{src_path}").decode().strip()
        content = _git("cat-file", "blob", blob_id)
        if git_blob_sha1(content) != blob_id:
            raise RuntimeError(f"Blob hash mismatch for {src_path}")
        (FROZEN_DIR / rel_dst).write_bytes(content)
        files[rel_dst] = {"source": src_path, "git_blob": blob_id}
    (FROZEN_DIR / "__init__.py").write_text(_SHIM_INIT, encoding="utf-8", newline="\n")
    (FROZEN_DIR / "demo_engine.py").write_text(_SHIM_DEMO_ENGINE, encoding="utf-8", newline="\n")
    commit_full = _git("rev-parse", V1_COMMIT).decode().strip()
    manifest = {"commit": commit_full, "verbatim": files, "shims": ["__init__.py", "demo_engine.py"]}
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    return manifest


def verify_frozen() -> list[str]:
    """Return a list of problems (empty when every vendored V1 file matches its pinned git blob)."""
    problems: list[str] = []
    if not MANIFEST.is_file():
        return [f"missing {MANIFEST}"]
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for rel_dst, meta in manifest.get("verbatim", {}).items():
        path = FROZEN_DIR / rel_dst
        if not path.is_file():
            problems.append(f"missing {rel_dst}")
            continue
        got = git_blob_sha1(path.read_bytes())
        if got != meta["git_blob"]:
            problems.append(f"{rel_dst}: blob {got} != pinned {meta['git_blob']}")
    if set(manifest.get("verbatim", {})) != set(VERBATIM_FILES):
        problems.append("manifest file list differs from VERBATIM_FILES")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verify", action="store_true", help="only verify the vendored files")
    args = ap.parse_args(argv)
    if not args.verify:
        manifest = freeze()
        print(f"froze {len(manifest['verbatim'])} files from {manifest['commit']}")
    problems = verify_frozen()
    for p in problems:
        print("ERROR", p, file=sys.stderr)
    if not problems:
        print("frozen V1 verified")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
