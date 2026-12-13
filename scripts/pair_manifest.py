"""Quy ước CSV dùng chung cho suy luận và đánh giá."""

from pathlib import PureWindowsPath

CATEGORIES = {"tops", "bottoms", "one-pieces"}
PHOTO_TYPES = {"model", "flat-lay"}
PAIR_COLUMNS = {"id", "person", "garment", "category"}


def record_pair_id(value: str | None, seen: set[str], line: int) -> str:
    # ID được dùng làm tên <id>.png trên cả Windows và Linux.
    pair_id = value or ""
    if (not pair_id or pair_id != pair_id.strip() or pair_id in {".", ".."}
            or any(char in '\\/:*?"<>|' or ord(char) < 32 for char in pair_id)
            or PureWindowsPath(f"{pair_id}.png").is_reserved()):
        raise ValueError(f"CSV dòng {line}: id không hợp lệ: {pair_id!r}")
    folded = pair_id.casefold()
    if folded in seen:
        raise ValueError(f"CSV dòng {line}: id trùng: {pair_id!r}")
    seen.add(folded)
    return pair_id
