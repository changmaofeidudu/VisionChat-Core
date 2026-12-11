from __future__ import annotations
import json
from functools import lru_cache
from pathlib import Path

from core.config import get_base_dir, resource_path

DARK_DEFAULTS = {
    "dark_incoming_min_channel": 24,
    "dark_incoming_max_delta": 74,
    "dark_outgoing_min_green": 64,
    "dark_outgoing_green_lead": 20,
}

def ui_profile():
    path = get_base_dir() / "config" / "ui_profile.json"
    return _load_profile(path if path.exists() else resource_path("defaults", "ui_profile.json"))


@lru_cache(maxsize=4)
def _load_profile(path: Path):
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict):
            raise ValueError
        data = {**DARK_DEFAULTS, **data}
        if any(type(value) not in (int, float) for value in data.values()):
            raise ValueError
        for key in ("incoming_min_delta", "incoming_max_delta", "incoming_min_channel", "neutral_spread",
                    "outgoing_min_green", "outgoing_green_lead", "bubble_min_width", "bubble_min_height",
                    "bubble_min_fill", "bubble_side_fraction", "dark_background", "row_min_height_fraction",
                    "row_max_height_fraction", "badge_red_min", "badge_green_max", "badge_blue_max",
                    "badge_height_min", "badge_height_max", "badge_ratio_min", "badge_ratio_max",
                    "badge_fill_min", "badge_glyph_min", *DARK_DEFAULTS):
            if type(data[key]) not in (int, float) or not 0 < data[key] <= 255:
                raise ValueError
        if not (0 < data["bubble_min_fill"] <= 1 and data["bubble_side_fraction"] < .5
                and data["badge_height_min"] <= data["badge_height_max"]
                and data["badge_ratio_min"] <= data["badge_ratio_max"] and data["badge_fill_min"] <= 1
                and data["incoming_min_delta"] <= min(data["incoming_max_delta"], data["dark_incoming_max_delta"])
                and data["row_min_height_fraction"] < data["row_max_height_fraction"] < 1):
            raise ValueError
        return data
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise ValueError("请恢复 config 文件夹中的 ui_profile.json 界面参数，再重启助手。") from exc
