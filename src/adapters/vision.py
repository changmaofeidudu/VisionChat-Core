from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from itertools import chain
from statistics import median

import cv2
import numpy as np
from PIL import Image, ImageFilter, ImageOps
try:
    from rapidocr import RapidOCR
except Exception as exc:
    # Keep the workbench available so its environment check can report the missing engine.
    RapidOCR = None
    _OCR_IMPORT_ERROR = exc
else:
    _OCR_IMPORT_ERROR = None

from core.llm import redact

from .ui_profile import ui_profile


def _edge_pixels(pixels):
    return np.concatenate((pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]))


def _ocr_image(image):
    rgb = image.convert("RGB")
    scale = 3 if rgb.height <= 32 else 2.5 if rgb.height <= 50 else 2 if rgb.height <= 96 else 1.5
    size = (round(rgb.width * scale), round(rgb.height * scale))
    background = tuple(np.median(_edge_pixels(np.asarray(rgb)), axis=0).astype(int))
    return ImageOps.expand(rgb.resize(size, Image.Resampling.LANCZOS), border=9, fill=background)


def _ocr_lines(texts, boxes):
    if len(texts) < 2 or boxes is None or len(boxes) != len(texts):
        return "".join(texts).strip()
    regions = [(float(np.mean(box[:, 1])), float(np.min(box[:, 0])), float(np.ptp(box[:, 1])), text)
               for box, text in zip(np.asarray(boxes), texts)]
    tolerance = max(2, median(region[2] for region in regions) * .45)
    lines = []
    for region in sorted(regions):
        if not lines or region[0] - median(item[0] for item in lines[-1]) > tolerance:
            lines.append([])
        lines[-1].append(region)
    return "\n".join("".join(item[3] for item in sorted(line, key=lambda item: item[1])).strip()
                     for line in lines if any(item[3].strip() for item in line))


def _contrast_variants(image):
    luminance = image.convert("L")
    if image.mode != "L":
        # Drop ClearType color fringes while keeping the anti-aliased strokes.
        yield luminance
    gray = np.asarray(luminance)
    lo, hi = np.percentile(gray, (.5, 99.5))
    if hi - lo < 8:
        return
    if np.median(_edge_pixels(gray)) < (hi + lo) / 2:
        gray, lo, hi = 255 - gray, 255 - hi, 255 - lo
    stretched = np.clip((gray - lo) * (255 / (hi - lo)), 0, 255).astype(np.uint8)
    stretched_image = Image.fromarray(stretched)
    yield stretched_image
    yield stretched_image.filter(ImageFilter.UnsharpMask(radius=1.0, percent=80, threshold=3))
    _, binary = cv2.threshold(stretched, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    yield Image.fromarray(binary)


def _text_ink(image):
    gray = np.asarray(image.convert("L"))
    wide = image.width >= 160
    # Top and bottom window chrome can dominate the edge pixels of a wide crop.
    background = np.median(gray if wide else _edge_pixels(gray))
    contrast = np.abs(gray - background)
    ink = contrast >= 18
    if wide:
        # Even a faint divider can become prominent after contrast stretching.
        row_ink = np.count_nonzero(contrast >= 8, axis=1)
        horizontal_rows = row_ink >= image.width * .65
        if horizontal_rows.any():
            ink[horizontal_rows] = False
            pixels = np.array(image if image.mode == "L" else image.convert("RGB"))
            pixels[horizontal_rows] = np.median(pixels, axis=(0, 1))
            image = Image.fromarray(pixels)
    return image, ink


def _compact_ink(image, ink=None):
    if ink is None:
        image, ink = _text_ink(image)
    ys, xs = np.nonzero(ink)
    if xs.size < 4:
        return None
    margin = 5
    return image.crop((max(0, xs.min() - margin), max(0, ys.min() - margin),
                       min(image.width, xs.max() + 1 + margin), min(image.height, ys.max() + 1 + margin)))


class Vision:
    def __init__(self, min_score: float = 0.76):
        if RapidOCR is None:
            raise RuntimeError("本地 OCR 组件无法加载") from _OCR_IMPORT_ERROR
        self.engine = RapidOCR(params={
            "EngineConfig.onnxruntime.intra_op_num_threads": 2,
            "EngineConfig.onnxruntime.inter_op_num_threads": 1,
            "Global.min_side_len": 15,
            "Global.text_score": 0.4,
            "Det.thresh": 0.25,
            "Det.box_thresh": 0.42,
            "Det.unclip_ratio": 1.7,
        })
        self.min_score = min_score
        self.cache = {}

    def read(self, image, single: bool = False, min_score: float | None = None) -> str:
        if not image.width or not image.height:
            return ""
        threshold = self.min_score if min_score is None else min_score
        key = (image.mode, image.size, single, threshold, hashlib.blake2b(image.tobytes(), digest_size=16).digest())
        if key not in self.cache:
            result = self._read_with_fallback(image, single, threshold)
            if len(self.cache) >= 256:
                self.cache.clear()
            self.cache[key] = result
        return self.cache[key]

    def _read_with_fallback(self, image, single, threshold):
        def recognize(sample, single):
            out = self.engine(_ocr_image(sample), use_cls=False, use_det=not single)
            texts = getattr(out, "txts", None)
            if texts is None or not len(texts):
                return ""
            indices = [i for i, part in enumerate(texts) if part.strip()]
            if not indices:
                return ""
            boxes = getattr(out, "boxes", None)
            if boxes is not None and len(boxes) != len(texts):
                boxes = None
            scores = getattr(out, "scores", None)
            has_scores = scores is not None and len(scores) > 0
            if has_scores and len(scores) != len(texts):
                raise ValueError("文字识别不清（置信度与文字框数量不一致），请人工确认")
            if not single and boxes is not None and has_scores and len(indices) > 1:
                boxes = np.asarray(boxes, dtype=float)
                dx, dy = np.abs(boxes[:, 1] - boxes[:, 0]).T
                tilted = dy > .30 * dx
                # A confident horizontal line is the evidence needed to discard isolated emoji artifacts.
                if any(not tilted[i] and float(scores[i]) >= .85 and sum(not ch.isspace() for ch in texts[i]) >= 2
                       for i in indices):
                    widths, heights = np.ptp(boxes, axis=1).T
                    indices = [i for i in indices if not tilted[i] and not (
                        float(scores[i]) < .65 and widths[i] <= 1.45 * heights[i]
                        and len(texts[i].strip()) <= 3 and texts[i].strip().isascii()
                    )]
            parts = [texts[i] for i in indices]
            text = _ocr_lines(parts, [boxes[i] for i in indices] if boxes is not None else None)
            if not has_scores:
                return text
            scores = [float(scores[i]) for i in indices]
            weights = [len("".join(part.split())) for part in parts]
            score = scores[0] if len(scores) == 1 else np.average(scores, weights=weights)
            main_box_floor = max(.52, threshold - .16)
            # Single characters and punctuation can be isolated by the detector.
            if score < threshold or (
                score < min(.86, threshold + .06)
                and any(value < main_box_floor and sum(char.isalnum() for char in part) >= 2
                        for part, value in zip(parts, scores))
            ):
                preview = " ".join(redact(text).split())[:20]
                raise ValueError(f"文字识别不清（初步「{preview}」分={score:.2f}，最低={min(scores):.2f}），请人工确认")
            return text

        error = None

        def try_samples(samples, single):
            nonlocal error
            for sample in samples:
                try:
                    if result := recognize(sample, single):
                        return result
                except ValueError as exc:
                    error = exc
            return ""

        ink = None
        if image.width >= 160:
            clean, ink = _text_ink(image)
            if clean is not image and np.count_nonzero(ink) < 4:
                return ""
            image = clean

        if result := try_samples((image,), single):
            return result
        compact = _compact_ink(image, ink) if not single else None
        if compact is not None and compact.size != image.size:
            if result := try_samples((compact,), single=False):
                return result
        if result := try_samples(_contrast_variants(image), single):
            return result
        # Only bypass detection on a short, nonblank crop.
        if (compact is not None and compact.height <= 54
                and compact.width <= max(240, compact.height * 6)):
            if result := try_samples(chain((compact,), _contrast_variants(compact)), single=True):
                return result
        if error is not None:
            raise error
        return ""

    def badge(self, image, dpi=96):
        profile = ui_profile()
        scale = dpi / 96
        rgb = np.asarray(image.convert("RGB"))
        r, g, b = rgb.transpose(2, 0, 1)
        red = ((r > profile["badge_red_min"]) & (g < profile["badge_green_max"])
               & (b < profile["badge_blue_max"])).astype(np.uint8)
        shapes, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates = []
        for shape in shapes:
            x, y, w, h = cv2.boundingRect(shape)
            if not (profile["badge_height_min"] * scale <= h <= profile["badge_height_max"] * scale
                    and profile["badge_ratio_min"] <= w / h <= profile["badge_ratio_max"]
                    and cv2.contourArea(shape) > profile["badge_fill_min"] * w * h):
                continue
            crop = rgb[y:y + h, x:x + w]
            mask = np.zeros((h, w), np.uint8)
            cv2.drawContours(mask, [shape - np.array([x, y], dtype=np.int32)], -1, 255, -1)
            kernel = max(2, round(h * .11))
            interior = cv2.erode(mask, np.ones((kernel, kernel), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
            white = (crop.min(axis=2) > profile["badge_glyph_min"]) & (interior > 0)
            if white.sum() < 3:
                continue
            glyph = Image.fromarray(np.where(white, 0, 255).astype(np.uint8))
            tight = glyph.crop(ImageOps.invert(glyph).getbbox())
            pad = max(3, round(h * .13))
            centered = Image.new("L", (max(w, tight.width) + 2 * pad, max(h, tight.height) + 2 * pad), 255)
            centered.paste(tight, ((centered.width - tight.width) // 2, (centered.height - tight.height) // 2))
            for sample in (centered, ImageOps.invert(centered)):
                try:
                    digits = self.read(sample, single=True, min_score=.72)
                except ValueError:
                    continue
                if re.fullmatch(r"[1-9][0-9]?", digits):
                    candidates.append(int(digits))
                    break
        return candidates[0] if len(candidates) == 1 else None

    def bubbles(self, image, dpi=96):
        profile = ui_profile()
        scale = dpi / 96
        rgb = np.asarray(image.convert("RGB"), dtype=np.int16)
        background = np.median(rgb[::3, ::3], axis=(0, 1))
        dark = np.median(np.asarray(image.convert("L"))[::3, ::3]) < profile["dark_background"]
        delta = np.abs((rgb - background).mean(axis=2))
        max_delta = profile["dark_incoming_max_delta" if dark else "incoming_max_delta"]
        min_channel = profile["dark_incoming_min_channel" if dark else "incoming_min_channel"]
        min_green = profile["dark_outgoing_min_green" if dark else "outgoing_min_green"]
        green_lead = profile["dark_outgoing_green_lead" if dark else "outgoing_green_lead"]
        neutral_spread = max(profile["neutral_spread"], np.ptp(background) + 4)
        neutral = ((delta >= profile["incoming_min_delta"]) & (delta <= max_delta)
                   & (rgb.min(axis=2) >= min_channel) & (np.ptp(rgb, axis=2) <= neutral_spread))
        red, g, blue = rgb.transpose(2, 0, 1)
        green = ((g >= min_green) & (g - red >= green_lead) & (g - blue >= green_lead))
        found = []
        side_fraction = profile["bubble_side_fraction"]
        for side, mask in (("in", neutral), ("out", green)):
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                x, y, w, h = cv2.boundingRect(contour)
                if (w < profile["bubble_min_width"] * scale or h < profile["bubble_min_height"] * scale
                        or cv2.contourArea(contour) < w * h * profile["bubble_min_fill"]):
                    continue
                if (side == "in" and x > image.width * side_fraction) or (side == "out" and x + w < image.width * (1 - side_fraction)):
                    continue
                if x <= 0 or y <= 0 or x + w >= image.width or y + h >= image.height:
                    continue
                found.append((y, x, w, h, side))
        found.sort()
        return found


@dataclass(frozen=True)
class ChatMessage:
    shape: tuple
    text_pixels: bytes | None
    crop: tuple[int, int, int, int] | None = field(compare=False)
    media_fingerprint: bytes | None = field(default=None, compare=False, repr=False)
    quote_crop: tuple[int, int, int, int] | None = field(default=None, compare=False, repr=False)

    @property
    def side(self):
        return self.shape[-1]


@dataclass(frozen=True)
class ChatSignature:
    size: tuple[int, int]
    messages: tuple[ChatMessage, ...]

    def added_incoming(self, previous: ChatSignature) -> int:
        """Find an appended incoming tail with an unchanged visible anchor."""
        old, new = previous.messages, self.messages
        if self.size != previous.size or not old or not new:
            return 0
        same_layout = new[:len(old)] == old
        if same_layout and len(new) > len(old):
            tail = new[len(old):]
            return len(tail) if all(message.side == "in" and message.crop for message in tail) else 0
        if same_layout and all(b.media_fingerprint == a.media_fingerprint for b, a in zip(old, new)):
            return 0

        # Retain at least two structural anchors moving by the same amount.
        matches = []
        for overlap in range(2, min(len(old), len(new) - 1) + 1):
            before, after = old[-overlap:], new[:overlap]
            shift = after[0].shape[0] - before[0].shape[0]
            if shift >= 0 or old[-1].shape[0] < self.size[1] * .55:
                continue
            if all(a.shape[0] - b.shape[0] == shift and a.shape[1:] == b.shape[1:]
                   and a.text_pixels == b.text_pixels for b, a in zip(before, after)):
                tail = new[overlap:]
                if all(message.side == "in" and message.crop for message in tail):
                    distance = _media_distance(before, after)
                    if same_layout:
                        # A stationary animation can change its pixels. At the same
                        # coordinates, require close matches at the shifted positions
                        # and evidence that keeping them in place fits worse.
                        stationary = _media_distance(old[:overlap], after)
                        if distance > 1 or not np.isfinite(stationary) or stationary - distance <= 1:
                            continue
                    matches.append((distance, overlap))
        if not matches:
            return 0
        # When appearance cannot distinguish the overlaps, take the smallest shift.
        _, overlap = min(matches, key=lambda match: (match[0], -match[1]))
        return len(new) - overlap


def _media_distance(before, after):
    total, samples = 0, 0
    for old, new in zip(before, after):
        a, b = old.media_fingerprint, new.media_fingerprint
        if a and b:
            total += sum(abs(x - y) for x, y in zip(a, b))
            samples += len(a)
    return total / samples if samples else float("inf")


def _media_fingerprint(image, rect):
    sample = image.crop(rect).convert("RGB").resize((8, 8), Image.Resampling.BOX)
    return bytes(channel // 16 for channel in sample.tobytes())


def _nearest_avatar(block, avatars, scale):
    top, left, width, _ = block
    candidates = []
    for avatar in avatars:
        y, x, w, _, side = avatar
        gap = left - (x + w) if side == "in" else x - (left + width)
        if -10 * scale <= top - y <= 18 * scale and -2 * scale <= gap <= 85 * scale:
            candidates.append(avatar)
    return min(candidates, key=lambda avatar: abs(top - avatar[0]), default=None)


def _split_media_block(block, residual, avatars, scale):
    y, x, w, h = block
    owner = _nearest_avatar(block, avatars, scale)
    if owner is None or not any(owner[0] < a[0] < y + h + 10 * scale and a[-1] == owner[-1] for a in avatars):
        return [block]
    # Closing can bridge narrow blank rows. A gap followed by a new avatar's
    # leading edge belongs between messages even when the contours joined.
    ink = residual[y:y + h, x:x + w]
    rows = np.flatnonzero(ink.any(axis=1))
    parts = []
    start = 0
    for end, following in zip(rows[:-1], rows[1:]):
        if following - end <= 1:
            continue
        next_owner = _nearest_avatar((y + following, x, w, h - following), avatars, scale)
        if next_owner is not None and next_owner[-1] == owner[-1] and next_owner[0] > owner[0]:
            parts.append((start, end + 1))
            start, owner = following, next_owner
    if not parts:
        return [block]
    parts.append((start, h))
    split = []
    for start, end in parts:
        left, top, width, height = cv2.boundingRect(ink[start:end].astype(np.uint8))
        split.append((y + start + top, x + left, width, height))
    return split


def _restore_media_outline(delta, rect, avatar, scale):
    # Recover a pale sticker surface that can be nearly the chat background.
    left, top, right, bottom = rect
    _, x, w, _, side = avatar
    dx, dy = round(24 * scale), round(8 * scale)
    height, width = delta.shape
    x0 = max(left - dx, x + w if side == "in" else 0)
    x1 = min(right + dx, x if side == "out" else width)
    y0, y1 = max(0, top - dy), min(height, bottom + dy)
    contours, _ = cv2.findContours((delta[y0:y1, x0:x1] >= 4).astype(np.uint8),
                                    cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        cx, cy, cw, ch = cv2.boundingRect(contour)
        l, t, r, b = x0 + cx, y0 + cy, x0 + cx + cw, y0 + cy + ch
        if l <= left and t <= top and r >= right and b >= bottom and cv2.contourArea(contour) >= .85 * cw * ch:
            return l, t, r, b
    return rect


def _merge_incoming_quotes(messages, surfaces, avatars, scale):
    incoming_avatars = [avatar for avatar in avatars if avatar[-1] == "in"]
    merged = []
    for message in sorted(messages, key=lambda item: item.shape):
        main = merged[-1] if merged else None
        if main is not None and main.side == message.side == "in" and main.text_pixels and message.text_pixels:
            y, x, w, h, _ = main.shape
            qy, qx, qw, qh, _ = message.shape
            overlap = min(x + w, qx + qw) - max(x, qx)
            surface = surfaces[message.shape]
            if (0 <= qy - (y + h) <= 12 * scale and qh < h and qh <= 32 * scale
                    and overlap >= .65 * min(w, qw) and surfaces[main.shape].min() >= 245
                    and 205 <= surface.min() <= surface.max() <= 244 and np.ptp(surface) <= 12):
                owner = _nearest_avatar(main.shape[:4], incoming_avatars, scale)
                quote_owner = _nearest_avatar(message.shape[:4], incoming_avatars, scale)
                if owner is not None and (quote_owner is None or quote_owner == owner):
                    layout = repr((qy - y, qx - x, qw, qh)).encode("ascii")
                    digest = hashlib.blake2s(main.text_pixels + message.text_pixels + layout, digest_size=12).digest()
                    crop = (min(x, qx), y, max(x + w, qx + qw), qy + qh)
                    merged[-1] = ChatMessage(main.shape, digest, crop, quote_crop=message.crop)
                    continue
        merged.append(message)
    return merged


def chat_signature(image, shapes, dpi=96) -> ChatSignature:
    # Text uses stable bubble geometry and a pixel digest. Media uses geometry
    # anchored to the adjacent avatar when visible, leaving the animation out.
    scale = dpi / 96
    rgb = np.asarray(image.convert("RGB"), dtype=np.int16)
    background = np.median(rgb[::4, ::4], axis=(0, 1))
    delta = np.abs(rgb - background).max(axis=2)
    residual = delta > 19
    width, height = image.size
    scrollbar = min(round(14 * scale), width // 24)
    if scrollbar:
        residual[:, width - scrollbar:] = False
    messages = []
    surfaces = {}
    for y, x, w, h, side in shapes:
        rect = (x, y, x + w, y + h)
        pixels = np.asarray(crop_bubble(image, (y, x, w, h, side)).convert("RGB"))
        surface = np.median(pixels, axis=(0, 1))
        surfaces[y, x, w, h, side] = surface
        colored = (np.ptp(pixels, axis=2) > 30) & (np.abs(pixels - surface).max(axis=2) > 30)
        if colored.mean() >= .10:
            digest = None
        else:
            ink_mask = np.abs(pixels.astype(np.int16) - surface).max(axis=2) > 20
            digest = hashlib.blake2s(ink_mask.tobytes(), digest_size=12).digest()
        fingerprint = _media_fingerprint(image, rect) if digest is None else None
        messages.append(ChatMessage((y, x, w, h, side), digest, rect, fingerprint))
        residual[max(0, y - 2):y + h + 2, max(0, x - 2):x + w + 2] = False

    kernel_side = max(3, round(5 * scale)) | 1
    kernel = np.ones((kernel_side, kernel_side), dtype=np.uint8)
    joined = cv2.morphologyEx(residual.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    blocks = sorted((y, x, w, h) for c in contours for x, y, w, h in (cv2.boundingRect(c),)
                    if w >= 14 * scale and h >= 18 * scale and (h <= height * .95 or w >= 24 * scale))
    avatars, content = [], []
    for y, x, w, h in blocks:
        edge = min(x, width - scrollbar - x - w)
        side = "in" if x + w / 2 < width / 2 else "out"
        if edge <= 30 * scale and 23 * scale <= min(w, h) <= max(w, h) <= 54 * scale and .8 <= w / h <= 1.25:
            avatars.append((y, x, w, h, side))
        else:
            content.append((y, x, w, h))
    if avatars:
        messages = _merge_incoming_quotes(messages, surfaces, avatars, scale)
    content = sorted(part for block in content for part in _split_media_block(block, residual, avatars, scale))
    owners = {block: _nearest_avatar(block, avatars, scale) for block in content}
    for avatar in avatars:
        y, x, w, h, side = avatar
        if any(m.side == side and abs(m.shape[0] - y) <= 12 * scale for m in messages):
            continue
        neighbor = [block for block in content if owners[block] == avatar]
        if neighbor:
            ceil_y = min(
                [b_y - (10 * scale if b_side == side else 0)
                 for b_y, _, _, _, b_side in avatars if b_y > y + 12 * scale]
                + [m.shape[0] for m in messages if m.shape[0] > y + 12 * scale],
                default=y + 180 * scale,
            )
            ceil_y = min(ceil_y, y + 180 * scale)
            left_min = min(b[1] for b in neighbor)
            right_max = max(b[1] + b[2] for b in neighbor)
            extra = [block for block in content if owners[block] is None
                     and y - 10 * scale <= block[0] < ceil_y
                     and block[1] < right_max + 12 * scale and block[1] + block[2] > left_min - 12 * scale]
            neighbor.extend(extra)
            rect = (min(b[1] for b in neighbor), min(b[0] for b in neighbor),
                    max(b[1] + b[2] for b in neighbor), max(b[0] + b[3] for b in neighbor))
            rect = _restore_media_outline(delta, rect, avatar, scale)
            content = [block for block in content if block not in neighbor]
        else:
            rect = None
        fingerprint = _media_fingerprint(image, rect) if rect else None
        messages.append(ChatMessage((y, x, w, h, side), None, rect, fingerprint))
    stray_seen: set[tuple[int, str]] = set()
    step_y = max(1, round(16 * scale))
    for y, x, w, h in content:
        # Ignore centered timestamps/separators and clipped partial fragments at the top viewport edge.
        if x > width * .34 and x + w < width * .66 and h <= 28 * scale:
            continue
        if y <= 4 * scale and y + h < height * .25:
            continue
        lane = "in" if x <= width * .34 else "out" if x + w >= width * .66 else "?"
        if x <= width * .34 and x + w >= width * .66:
            lane = "?"
        bucket = (round(y / step_y) * step_y, lane)
        if bucket in stray_seen:
            continue
        stray_seen.add(bucket)
        rect = (x, y, x + w, y + h)
        messages.append(ChatMessage((bucket[0], 0, 0, 0, lane), None, rect, _media_fingerprint(image, rect)))
    return ChatSignature(image.size, tuple(sorted(messages, key=lambda message: message.shape)))


def crop_bubble(image, shape):
    top, left, width, height, _ = shape
    horizontal = round(min(width * .018, height * .045))
    vertical = round(height * .035)
    return image.crop((left + horizontal, top + vertical, left + width - horizontal, top + height - vertical))


def same_draft_frame(image, previous) -> bool:
    """Allow a single blinking caret, including its antialiased edge, and subtle outer-rim shading."""
    if not image.width or not image.height or not previous.width or not previous.height:
        return False
    if image.size != previous.size:
        previous = previous.resize(image.size, Image.Resampling.BILINEAR)
    a = np.asarray(image.convert("RGB"), dtype=np.int16)
    b = np.asarray(previous.convert("RGB"), dtype=np.int16)
    diff = np.abs(a - b).max(axis=2)
    ys, xs = np.where(diff > 18)
    if not xs.size:
        return True
    left, right, top, bottom = xs.min(), xs.max(), ys.min(), ys.max()
    is_caret = right - left <= 3 and bottom - top < 42
    if min(image.size) > 16 and not is_caret:
        if (diff[:3] > 36).any() or (diff[-3:] > 36).any() or (diff[:, :3] > 36).any() or (diff[:, -3:] > 36).any():
            return False
        diff = diff[3:-3, 3:-3]
        ys, xs = np.where(diff > 18)
        if not xs.size:
            return True
        left, right, top, bottom = xs.min(), xs.max(), ys.min(), ys.max()
    if right - left > 3 or bottom - top >= 42:
        return False
    caret = diff[top:bottom + 1, left:right + 1]
    if right - left == 3:
        # A fourth column is only allowed as a faint antialiased edge.
        edge_contrast = min(caret[:, 0].max(), caret[:, -1].max())
        if 2 * edge_contrast >= caret.max():
            return False
    components, _ = cv2.connectedComponents((caret > 18).astype(np.uint8), connectivity=8)
    return components == 2  # Background and one contiguous mark.


def blank(image, reference) -> bool:
    if not image.width or not image.height or not reference.width or not reference.height:
        return False
    reference = reference.convert("RGB")
    edge_limit = 32 if min(reference.size) > 12 else 16
    if max(hi - lo for lo, hi in reference.getextrema()) > edge_limit:
        return False
    if min(reference.size) > 12:
        interior = reference.crop((3, 3, reference.width - 3, reference.height - 3))
        if max(hi - lo for lo, hi in interior.getextrema()) > 16:
            return False
    return same_draft_frame(image, reference)
