"""IM calibration on a static client screenshot. All rectangles use client pixels."""
import ctypes

import cv2
import numpy as np

from .ui_profile import ui_profile
from .vision import blank

# Default ratios for a chat layout with a bottom toolbar.
REGIONS_TOOLBAR_BOTTOM = {
    "row": (.046, .117, .230, .212),
    "badge": (.067, .119, .096, .168),
    "name": (.087, .130, .188, .174),
    "title": (.240, .052, .680, .106),
    "chat": (.235, .120, .994, .785),
    "draft": (.246, .808, .982, .915),
    "send": (.930, .918, .988, .982),
}
REGIONS_TOOLBAR_TOP = {
    "row": (.052, .111, .253, .208),
    "badge": (.073, .113, .104, .162),
    "name": (.097, .125, .214, .170),
    "title": (.267, .039, .703, .092),
    "chat": (.255, .106, .992, .755),
    "draft": (.261, .790, .984, .910),
    "send": (.906, .917, .982, .981),
}
REGIONS = REGIONS_TOOLBAR_BOTTOM


class CalibrationPending(ValueError):
    """The window is visible and automatic calibration can retry on a later frame."""

# 高对比配色（避开左侧聊天窗口绿条撞色）与短标签
STYLE_MAP = {
    "row":   ("#FF6B00", "1.整行"),
    "badge": ("#E11D48", "2.红点"),
    "name":  ("#D97706", "3.备注"),
    "title": ("#7C3AED", "4.标题"),
    "chat":  ("#0284C7", "5.消息区"),
    "draft": ("#2563EB", "6.输入区"),
    "send":  ("#DC2626", "7.发送"),
}


def _scale_boxes(size, ratios):
    w, h = size
    return {
        key: [round(x * w), round(y * h), round(r * w), round(b * h)]
        for key, (x, y, r, b) in ratios.items()
    }


def recommended_boxes(size, variant="auto"):
    return _scale_boxes(size, REGIONS_TOOLBAR_TOP if variant == "toolbar-top" else REGIONS_TOOLBAR_BOTTOM)


def resolve_vision_boxes(image, local, locate):
    """Check the model's suggestions against client geometry and local layout."""
    try:
        normalized = locate(image)
        boxes = _scale_boxes(image.size, {key: [value / 1000 for value in normalized[key]] for key in REGIONS})
        check_boxes(image.size, boxes)
        w, h = image.size
        for key, (x, y, r, b) in boxes.items():
            lx, ly, lr, lb = local[key]
            local_width, local_height = lr - lx, lb - ly
            width_ratio, height_ratio = (r - x) / local_width, (b - y) / local_height
            if key in ("row", "chat", "draft"):
                reasonable_size = .65 <= width_ratio <= 1.5 and .65 <= height_ratio <= 1.6
            else:
                reasonable_size = .45 <= width_ratio <= 2 and .45 <= height_ratio <= 2
            if (not reasonable_size or abs((x + r) - (lx + lr)) > max(w * .10, local_width)
                    or abs((y + b) - (ly + lb)) > max(h * .10, local_height)):
                raise ValueError("视觉框选的区域比例或位置与本地布局差异过大")
        if (boxes["title"][0] < boxes["row"][2] or boxes["draft"][0] < boxes["row"][2]
                or boxes["send"][0] < boxes["chat"][0] or boxes["send"][1] < boxes["draft"][3]):
            raise ValueError("视觉框选的标题、输入区或发送按钮位置异常")
        draft = image.crop(boxes["draft"])
        if not blank(draft, draft):
            raise ValueError("视觉框选的输入区包含文字或工具栏")
    except ValueError as exc:
        return local, str(exc)
    return boxes, None


def box_ratios(size, boxes):
    check_boxes(size, boxes)
    w, h = size
    return {key: [x / w, y / h, r / w, b / h]
            for key in REGIONS for x, y, r, b in (boxes[key],)}


def window_dpi(handle):
    try:
        fn = ctypes.windll.user32.GetDpiForWindow
    except AttributeError:
        monitor_for_window = ctypes.windll.user32.MonitorFromWindow
        monitor_for_window.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        monitor_for_window.restype = ctypes.c_void_p
        read_monitor = ctypes.windll.shcore.GetDpiForMonitor
        read_monitor.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_uint),
                                 ctypes.POINTER(ctypes.c_uint)]
        x, y = ctypes.c_uint(), ctypes.c_uint()
        monitor = monitor_for_window(handle, 2)  # MONITOR_DEFAULTTONEAREST
        dpi = x.value if read_monitor(monitor, 0, ctypes.byref(x), ctypes.byref(y)) == 0 else 0
    else:
        fn.argtypes = [ctypes.c_void_p]
        fn.restype = ctypes.c_uint
        dpi = fn(handle)
    if not dpi:
        raise ValueError("无法读取聊天窗口的缩放比例，请恢复窗口后重试。")
    return dpi


def check_boxes(size, boxes):
    w, h = size
    for key in REGIONS:
        rect = boxes.get(key) if isinstance(boxes, dict) else None
        if not isinstance(rect, (list, tuple)) or len(rect) != 4 or any(type(v) is not int for v in rect):
            raise ValueError("还有区域未框选，请完成七处校准。")
        x, y, r, b = rect
        if not (0 <= x < r <= w and 0 <= y < b <= h and min(r - x, b - y) >= 5):
            raise ValueError("框选范围过小或超出聊天窗口，请调整。")
    x, y, r, b = boxes["row"]
    profile = ui_profile()
    if r > boxes["chat"][0] or not profile["row_min_height_fraction"] <= (b - y) / h <= profile["row_max_height_fraction"]:
        raise ValueError("请重画第一行，仅框住左侧一条完整会话。")
    for key in ("badge", "name"):
        left, top, right, bottom = boxes[key]
        if not (x <= left < right <= r and y <= top < bottom <= b):
            raise ValueError("请把数字红标和备注框画在第一行会话内。")
    chat_width = boxes["chat"][2] - boxes["chat"][0]
    dx, dy, dr, db = boxes["draft"]
    if dr - dx < chat_width * .80 or db - dy < max(30, h * .055):
        raise ValueError("输入区范围太小。请框住整块可打字的空白区域，以便发现多行草稿。")
    if boxes["title"][3] > boxes["chat"][1] or boxes["chat"][3] > boxes["draft"][1]:
        raise ValueError("请按实际位置框选标题、消息区和输入区，避免上下重叠。")


def preflight(image, ui_cfg, dpi):
    if list(image.size) != ui_cfg.get("size") or ui_cfg.get("dpi") != dpi:
        raise ValueError("聊天窗口尺寸或缩放比例已变化，或旧校准缺少缩放记录。请重新框选并保存。")
    boxes = ui_cfg.get("boxes")
    check_boxes(image.size, boxes)
    _check_light_background(image, boxes)


def _check_light_background(image, boxes):
    chat = np.asarray(image.crop(boxes["chat"]).convert("L"))
    if np.median(chat[::4, ::4]) < ui_profile()["dark_background"]:
        raise ValueError("请把聊天窗口切换为浅色模式，打开普通单聊，再重试。")


def _layout_edge(scores, start, end):
    """Find a single sustained edge above the local difference noise."""
    start, end = max(0, start), min(len(scores), end)
    if end <= start:
        return None
    section = scores[start:end]
    noise = np.median(section)
    peak = section.max()
    if peak < noise + max(3, 5 * np.median(np.abs(section - noise))):
        return None
    near_peak = np.flatnonzero(section >= max(peak * .8, noise + 3))
    if near_peak[-1] - near_peak[0] > 4:
        return None
    return start + (int(near_peak[0]) + int(near_peak[-1]) + 1) // 2


def _runs(mask):
    edges = np.flatnonzero(np.diff(mask.astype(np.int8), prepend=0, append=0))
    return zip(edges[::2].tolist(), edges[1::2].tolist())


def _avatar_boxes(gray, nav, header, px):
    """Find square avatar bands, using texture and the adjacent row background."""
    top, bottom = header - px(4), gray.shape[0] - px(10)
    left = nav + px(8)
    band = gray[top:bottom, left:nav + px(70)]
    background = np.median(gray[top:bottom, nav + px(2):left], axis=1)
    contrast = np.abs(band - background[:, None]) >= 8
    sample = band[:, :px(52) - px(8)]
    texture = np.abs(sample[:, 2:] - sample[:, :-2]) >= 10
    active = ((contrast[:, :sample.shape[1]].sum(axis=1) >= px(16))
              | (texture.sum(axis=1) >= px(8)))
    avatars = []
    for y, b in _runs(active):
        height = b - y
        if y == 0 or b == len(active) or not px(27) <= height <= px(53):
            continue
        columns = contrast[y:b].mean(axis=0) >= .45
        square = next(((x, r) for x, r in _runs(columns)
                       if x <= px(18) and abs(r - x - height) <= px(8)), None)
        if square:
            x, r = square
            avatars.append((left + x, top + y, left + r, top + b))
    return avatars


def _send_button(image, gray, split, draft_top, px):
    w, h = image.size
    x0, y0 = max(split + px(20), w - px(220)), max(draft_top + px(5), h - px(90))
    r, g, b = np.asarray(image.crop((x0, y0, w, h)).convert("RGB"), dtype=np.int16).transpose(2, 0, 1)
    surface = gray[y0:, x0:]
    delta = surface - np.median(surface)
    neutral = (np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)) <= 18
    green = (g >= 85) & (g - r >= 36) & (g - b >= 23)
    candidates = set()
    for mask in (green, neutral & (delta >= 7), neutral & (delta <= -7)):
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, width, height = cv2.boundingRect(contour)
            right, bottom = x0 + x + width, y0 + y + height
            if (px(48) <= width <= px(132) and px(22) <= height <= px(48)
                    and 1.35 <= width / height <= 5
                    and 0 < w - right <= px(52) and 0 < h - bottom <= px(48)
                    and x > 0 and y > 0 and cv2.contourArea(contour) >= .66 * width * height):
                candidates.add((x0 + x, y0 + y, right, bottom))
    if len(candidates) == 1:
        x, y, r, b = candidates.pop()
        pad = px(1)
        return [x - pad, y - pad, min(w, r + pad), min(h, b + pad)]
    return None


def _toolbar_band(gray, split, start, end, px):
    """Locate a row of small aligned icons in the left part of the composer."""
    if end - start < px(13):
        return None
    strip = gray[start:end, split + px(5):split + px(190)]
    if not strip.size:
        return None
    ink = np.abs(strip - np.median(strip)) >= 18
    contours, _ = cv2.findContours(ink.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    icons = sorted((x, y, w, h) for x, y, w, h in map(cv2.boundingRect, contours)
                   if px(7) <= w <= px(25) and px(8) <= h <= px(26))
    for x, y, w, h in icons:
        if x > px(36):
            break
        aligned = [(xi, yi, wi, hi) for xi, yi, wi, hi in icons
                   if abs(yi + hi / 2 - (y + h / 2)) <= px(5)]
        if len(aligned) >= 3 and all(px(4) <= nxt[0] - (prev[0] + prev[2]) <= px(38)
                                     for prev, nxt in zip(aligned, aligned[1:])):
            top = min(yi for _, yi, _, _ in aligned)
            bottom = max(yi + hi for _, yi, _, hi in aligned)
            if strip[top:bottom].var() >= 12:
                return start + top, start + bottom
    return None


def detect_boxes(image, dpi=96, variant="auto") -> dict | None:
    """Infer IM client rectangles from screenshot pixels and monitor DPI."""
    w, h = image.size
    if not isinstance(dpi, (int, float)) or not np.isfinite(dpi) or dpi < 48:
        return None
    scale = dpi / 96.0

    def px(value):
        return round(value * scale)

    if w < px(440) or h < px(320):
        return None
    gray = np.asarray(image.convert("L"), dtype=np.int16)
    split_limit = min(round(w * .46), px(420))
    left = gray[:, :split_limit + 2]
    differences = np.abs(left[:, 2:] - left[:, :-2])
    peaks = np.median(differences, axis=0)
    # Aligned avatars can occupy over half the viewport, but leave gaps between rows.
    continuous = (differences >= np.maximum(3, peaks * .55)).mean(axis=0) >= .75
    vertical = np.pad(np.where(continuous, peaks, 0), 1)
    nav = _layout_edge(vertical, px(32) - 1, px(88) + 1)
    if nav is None:
        return None
    split = _layout_edge(vertical, nav + px(150) - 1, split_limit + 1)
    if split is None:
        return None

    right = gray[:, split + px(20):w - px(20)]
    differences = np.abs(right[2:] - right[:-2])
    margin = px(45)
    # A large message attachment can span most of the pane but leaves space at its sides.
    horizontal = np.pad(np.minimum.reduce((
        np.median(differences, axis=1),
        np.median(differences[:, :margin], axis=1),
        np.median(differences[:, -margin:], axis=1),
    )), 1)
    header = _layout_edge(horizontal, px(50), px(115) + 1)
    draft_top = _layout_edge(horizontal, h - px(240), h - px(85) + 1)
    if header is None or draft_top is None or draft_top - header < px(80):
        return None
    top_bar = _layout_edge(horizontal, px(12), min(px(51), header - px(18)))
    title_top = px(3)
    if top_bar is not None:
        # A line alone is not a different title-bar surface.
        above = np.median(right[top_bar - px(6):top_bar - px(1)])
        below = np.median(right[top_bar + px(2):top_bar + px(7)])
        if abs(above - below) >= 4:
            title_top = top_bar + px(1)

    avatars = _avatar_boxes(gray, nav, header, px)
    if not avatars or avatars[0][1] > header + px(32):
        return None
    send = _send_button(image, gray, split, draft_top, px)
    if send is None:
        return None
    upper = _toolbar_band(gray, split, draft_top + px(2), min(draft_top + px(45), send[1] - px(9)), px)
    lower = _toolbar_band(gray, split, max(draft_top + px(5), send[1] - px(13)),
                          min(h, send[3] + px(7)), px)
    # Both bands can look like toolbars when one of them contains a user's draft.
    if (upper is None) == (lower is None):
        return None
    top_toolbar = upper is not None
    if (variant == "toolbar-bottom" and top_toolbar) or (variant == "toolbar-top" and not top_toolbar):
        return None
    pitch = px(68 if variant == "toolbar-top" or (variant == "auto" and top_toolbar) else 64)
    if len(avatars) > 1:
        centers = [(y + b) / 2 for _, y, _, b in avatars]
        gaps = np.diff(centers)
        adjacent = gaps[(px(50) <= gaps) & (gaps <= px(84))]
        if not len(adjacent):
            return None
        pitch = round(float(np.median(adjacent)))
        if np.any(np.abs(gaps - np.rint(gaps / pitch) * pitch) > px(4)):
            return None

    _, ay1, ax2, ay2 = avatars[0]
    ry1 = ay1 - (pitch - (ay2 - ay1)) // 2
    ry2 = ry1 + pitch
    if not header - px(16) <= ry1 <= header + px(26):
        return None
    boxes = {
        "row": [nav, ry1, split - 2, ry2],
        "badge": [max(nav, ax2 - px(14)), max(ry1, ay1 - px(10)),
                  min(split - 2, ax2 + px(16)), min(ry2, ay1 + px(20))],
        "name": [ax2 + px(4), max(ry1 + 2, ay1 - px(4)),
                 split - px(52), min(ry2 - 2, (ay1 + ay2) // 2 + px(4))],
        "title": [split + px(10), title_top, min(w - px(85), split + px(560)), header - 1],
        "chat": [split + px(3), header + px(2), w - px(6), draft_top],
        "draft": [split + px(16), upper[1] + px(5) if top_toolbar else draft_top + px(5),
                  w - px(20), (send[1] if top_toolbar else min(send[1], lower[0])) - 2],
        "send": send,
    }
    try:
        check_boxes(image.size, boxes)
    except ValueError:
        return None
    return boxes


def automatic_boxes(image, dpi, variant):
    boxes = detect_boxes(image, dpi=dpi, variant=variant)
    if boxes is None and variant != "auto":
        boxes = detect_boxes(image, dpi=dpi, variant="auto")
    if boxes is None:
        raise CalibrationPending("正在等待自动标定。请打开普通单聊，完整显示会话列表和发送按钮。需要微调时可暂停接待后「框选聊天窗口」。")
    draft = image.crop(boxes["draft"])
    if not blank(draft, draft):
        raise CalibrationPending("正在等待输入框空白。请先处理聊天窗口草稿，助手会继续自动标定。")
    return boxes


def _resize_saved_boxes(size, saved_size, ui_cfg):
    w, h = size
    old_w, old_h = saved_size
    aspect_change = (w / h) / (old_w / old_h)
    if not .8 <= aspect_change <= 1.25:
        raise ValueError("聊天窗口宽高比变化过大，请调整窗口或重新框选。")
    ratios = ui_cfg.get("ratios")
    if ratios is None:
        ratios = box_ratios(saved_size, ui_cfg.get("boxes"))
    if not isinstance(ratios, dict):
        raise ValueError("聊天窗口区域比例记录无效，请重新框选。")
    for key in REGIONS:
        rect = ratios.get(key)
        if (not isinstance(rect, (list, tuple)) or len(rect) != 4
                or any(type(v) not in (int, float) or not 0 <= v <= 1 for v in rect)):
            raise ValueError("聊天窗口区域比例记录无效，请重新框选。")
    boxes = _scale_boxes(size, {key: ratios[key] for key in REGIONS})
    check_boxes(size, boxes)
    return boxes


def resolve_runtime_boxes(image, ui_cfg, dpi, allow_dark=True):
    saved_size = ui_cfg.get("size")
    if (not isinstance(saved_size, (list, tuple)) or len(saved_size) != 2
            or any(type(dim) is not int or dim < 80 for dim in saved_size)
            or min(image.size) < 80 or not dpi or dpi < 0):
        raise ValueError("窗口尺寸或缩放记录无效，请重新框选。")
    saved_boxes = ui_cfg.get("boxes")
    if tuple(saved_size) == image.size and ui_cfg.get("dpi") == dpi:
        check_boxes(image.size, saved_boxes)
        boxes = {key: list(saved_boxes[key]) for key in REGIONS}
    else:
        boxes = detect_boxes(image, dpi=dpi, variant=ui_cfg.get("variant", "auto"))
        if boxes is None:
            boxes = _resize_saved_boxes(image.size, saved_size, ui_cfg)
    if not allow_dark:
        _check_light_background(image, boxes)
    return boxes


