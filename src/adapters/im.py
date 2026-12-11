from __future__ import annotations
import base64, difflib, io, re, time, unicodedata
from dataclasses import dataclass, replace
import cv2
import numpy as np
from PIL import Image
from core.scheduler import GROUP_TITLE_PATTERN, SessionScheduler, contact_key, fuzzy_contact_match, identity
from core.session import ReplyEngine
from core.store import PURE_MEDIA_TEXT, UNKNOWN_CUSTOMER_TEXT
_VOICE_BUBBLE_RE = re.compile(
    r"^(?:[()\[\]{}<>/\\|*.\s]+\s*)*(?:\d{1,2}\s*(?:[\"”″''’‘`]|秒|s)|(?:[()\[\]{}<>/\\|*.]{2,}\s*\d{0,2}))$"
)
_RECALL_NOTICE_RE = re.compile(r"撤回了一条消息|recalledamessage", re.IGNORECASE)
from .base import BasePlatformAdapter
from .calibration import window_dpi
from .desktop import capture_client, clear_draft, click, single_line_reply, type_text, user_in_target
from .vision import ChatSignature, _compact_ink, blank, chat_signature, crop_bubble, same_draft_frame

def normalize_ocr_text(text: str) -> str:
    norm = unicodedata.normalize("NFKC", text or "").casefold()
    return re.sub(r"[\s\u3000，。！？、：；,.!?:;\"'“”‘’()（）【】\[\]~～·\-—_/|\\]+", "", norm)

def _ocr_edges_match(actual: str, expected: str) -> bool:
    if len(expected) < 8 or min(len(actual), len(expected)) < max(len(actual), len(expected)) * .80:
        return False
    matcher = difflib.SequenceMatcher(None, actual, expected, autojunk=False)
    if matcher.ratio() < .80:
        return False
    a, e, size = matcher.find_longest_match()
    actual_tail, expected_tail = actual[a + size:], expected[e + size:]
    return (a + len(actual_tail) <= 2 and e + len(expected_tail) <= 2
            and all(c.isalpha() for c in actual[:a] + expected[:e] + actual_tail + expected_tail))

def text_matches(actual: str, expected: str, min_ratio: float = 0.85) -> bool:
    a, e = normalize_ocr_text(actual), normalize_ocr_text(expected)
    if not a or not e:
        return False
    if a == e:
        return True
    if len(e) <= 4:
        return a == e
    if e in a or a in e:
        lo, hi = (a, e) if len(a) <= len(e) else (e, a)
        if len(lo) / len(hi) >= 0.82:
            return True
    return difflib.SequenceMatcher(None, a, e).ratio() >= min_ratio or _ocr_edges_match(a, e)

def clean_ocr_contact_name(raw: str) -> str:
    text = (raw or "").strip()
    cleaned = text.lstrip(".'\"`|·•,、:：").rstrip("'\"`|·•,、:：")
    return cleaned if any(char.isalnum() for char in cleaned) else text


def title_matches(actual: str, expected: str) -> bool:
    if GROUP_TITLE_PATTERN.search((actual or "").strip()) or GROUP_TITLE_PATTERN.search((expected or "").strip()):
        return False
    a, e = contact_key(actual), contact_key(expected)
    if not a or not e:
        return False
    if a == e or fuzzy_contact_match(a, e):
        return True
    for raw_with_emoji, key, other in ((expected, e, a), (actual, a, e)):
        if len(key) >= 4 and key != identity(raw_with_emoji):
            if ((other.startswith(key) and len(other) - len(key) <= 4 and other[len(key):].isascii())
                    or (other.endswith(key) and len(other) - len(key) <= 4 and other[:-len(key)].isascii())):
                return True
    return False

def _reply_tokens(value: str):
    # Strip emoji before NFKC so compatibility pictographs cannot turn into letters.
    value = "".join("😊" if c != "¦" and unicodedata.category(c) in ("So", "Sk") else c for c in value)
    value = "".join(unicodedata.normalize("NFKC", value).split())
    for index, char in enumerate(value):
        left_digit = value[max(0, index - 1):index].isdigit()
        right_digit = value[index + 1:index + 2].isdigit()
        if char == "😊":
            yield None  # OCR may read an ornament as a single zero.
        elif char in "~!":
            if left_digit and right_digit:
                yield char
            elif not (left_digit or right_digit):
                yield None
        elif char in "\ufe0e\ufe0f\u200d\u20e3":
            continue
        elif (not unicodedata.category(char).startswith("P") or char in "-/%"
              or (0 < index < len(value) - 1 and value[index - 1].isdigit() and value[index + 1].isdigit())):
            yield char


def exact_reply(actual, expected):
    observed = "".join(token for token in _reply_tokens(actual or "") if token is not None)
    tokens = list(_reply_tokens(expected or ""))
    if not any(token and token.isalnum() for token in tokens):
        return False
    # Track possible offsets so a real zero after an emoji is never made optional.
    offsets = {0}
    for token in tokens:
        if token is None:
            offsets |= {i + 1 for i in offsets if observed[i:i + 1] == "0"}
        else:
            offsets = {i + 1 for i in offsets if observed[i:i + 1] == token}
        if not offsets:
            break
    if len(observed) in offsets:
        return True
    # Only one final OCR stroke may be a caret. Preserve literal pipes elsewhere.
    caret_chars = ("|", "¦")
    if (len(observed) - 1 in offsets
            and unicodedata.normalize("NFKC", actual or "").rstrip().endswith(caret_chars)
            and not unicodedata.normalize("NFKC", expected or "").rstrip().endswith(caret_chars)):
        return True
    return _ocr_edges_match(observed, "".join(token for token in tokens if token is not None))


def echo_matches(actual: str, expected: str) -> bool:
    if exact_reply(actual, expected):
        return True
    obs = "".join(t for t in _reply_tokens(actual or "") if t is not None)
    exp = "".join(t for t in _reply_tokens(expected or "") if t is not None)
    if not obs or len(exp) < 8:
        return False
    if [c for c in obs if c.isdigit()] != [c for c in exp if c.isdigit()]:
        return False
    return difflib.SequenceMatcher(None, obs, exp).ratio() >= 0.88

def _centered_button_rects(mask):
    height, width = mask.shape
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if (w >= max(12, width * .32) and h >= max(8, height * .32)
                and 1.3 <= w / h <= 6 and x <= width / 2 < x + w and y <= height / 2 < y + h
                and cv2.contourArea(contour) >= .66 * w * h):
            yield x, y, w, h


def _has_button_label(button, tight=False):
    h, w = button.shape
    margin_y, margin_x = (1, 1) if tight else (max(1, h // 6), max(1, w // 6))
    inner = button[margin_y:h - margin_y, margin_x:w - margin_x]
    ys, xs = np.where(np.abs(inner - np.median(button)) >= 32)
    if not 8 <= len(xs) <= inner.size * .50:
        return False
    label_w, label_h = np.ptp(xs) + 1, np.ptp(ys) + 1
    max_fraction = .95 if tight else .70
    center_x, center_y = (xs.min() + xs.max() + 1) / 2, (ys.min() + ys.max() + 1) / 2
    return bool(.18 * w <= label_w <= max_fraction * w and .24 * h <= label_h <= max_fraction * h
                and abs(center_x - inner.shape[1] / 2) <= .12 * w
                and abs(center_y - inner.shape[0] / 2) <= .14 * h
                and 1.35 <= label_w / label_h <= 3.5)


def _looks_like_send_button(image):
    rgb = np.asarray(image.convert("RGB"), dtype=np.int16)
    if min(image.size) < 8:
        return False
    r, g, b = rgb.transpose(2, 0, 1)
    green = (g >= 95) & (g - r >= 52) & (g - b >= 32)
    gray = np.asarray(image.convert("L"), dtype=np.int16)
    for _, _, w, h in _centered_button_rects(green):
        if w < image.width or h < image.height or _has_button_label(gray, tight=True):
            return True

    edges = np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))
    background = np.median(edges)
    neutral = np.ptp(rgb, axis=2) <= 16
    for tone in (-1, 1):
        # Keep the gray button surface together even when text interrupts it.
        surface = neutral & ((gray - background) * tone >= 10)
        for x, y, w, h in _centered_button_rects(surface):
            if _has_button_label(gray[y:y + h, x:x + w]):
                return True
    # Older calibrations may frame only the label on the button surface.
    if 35 <= background <= 245 and neutral.mean() >= .95 and np.ptp(edges) <= 8 and 1.3 <= image.width / image.height <= 4:
        return _has_button_label(gray, tight=True)
    return False


@dataclass
class ProcessOutcome:
    kind: str
    contact: str
    customer_text: str = ""
    reply_text: str = ""
    reason: str = ""
    source: str = ""
    need_popup: bool = False
    retry_chat: tuple[int, ChatSignature] | None = None
    chat_after_reply: ChatSignature | None = None


class ChatChanged(ValueError):
    def __init__(self, frame, signature: ChatSignature, added: int):
        super().__init__("聊天内容刚发生变化，可能有新消息或人工操作")
        self.frame, self.signature, self.added = frame, signature, added


def _manual_yield(reason: str) -> bool:
    return reason.startswith(("已暂停", "检测到你正在使用聊天窗口", "你正在操作聊天窗口", "聊天窗口弹窗位于前台",
                              "检测到人工接管", "检测到人工移动鼠标", "聊天窗口点击位置被遮挡",
                              "Windows 未允许临时激活聊天窗口"))


def _media_dedup_key(signature: ChatSignature, count: int) -> str:
    # Anchor the batch to nearby chat history and ignore the media's own pixels.
    # Relative positions stay stable when incoming messages push the view upward.
    messages = signature.messages[-(count + 6):]
    top = messages[-1].shape[0]
    layout = tuple((message.shape[0] - top, message.shape[1:], message.text_pixels)
                   for message in messages)
    return repr((count, top if len(messages) == count else None, layout))


def _has_incoming_tail(history: ChatSignature, count: int) -> bool:
    return 0 < count <= len(history.messages) and all(
        message.side == "in" and message.crop is not None for message in history.messages[-count:]
    )


class VisualIMAdapter(BasePlatformAdapter):
    def __init__(self, win, boxes, rows, scheduler: SessionScheduler, reference, vision, stop, dpi=None,
                 *, settings_changed=None):
        self.win, self.boxes, self.rows = win, boxes, rows
        self.scheduler, self.reference, self.vision, self.stop = scheduler, reference, vision, stop
        self.dpi = dpi
        self.settings_changed = settings_changed
        self._open_retry = None
        self._ambiguous_visible_keys: set[str] = set()
        self._visible_contacts: list[str] = []

    def check_dpi(self):
        if self.dpi is not None and window_dpi(self.win.handle) != self.dpi:
            raise ValueError("聊天窗口窗口缩放已变化，已中止当前操作")

    def frame(self):
        if self.stop.is_set():
            raise ValueError("已暂停")
        self.check_dpi()
        image = capture_client(self.win)
        self.check_dpi()
        return image

    def area(self, img, key: str):
        return img.crop(self.boxes[key])

    def title(self, img) -> str:
        try:
            return self.vision.read(self.area(img, "title"), min_score=0.68)
        except ValueError as exc:
            raise ValueError(f"聊天标题识别异常：{exc}") from exc

    def has_send_button(self, img) -> bool:
        area = self.area(img, "send")
        try:
            if "发送" in normalize_ocr_text(self.vision.read(area, min_score=0.68)):
                return True
        except ValueError:
            pass
        return _looks_like_send_button(area)

    def bubbles(self, image):
        if self.dpi is None:
            return self.vision.bubbles(image)
        return self.vision.bubbles(image, dpi=self.dpi)

    def chat_signature(self, area) -> ChatSignature:
        return chat_signature(area, self.bubbles(area), self.dpi or 96)

    def _check_input_allowed(self):
        if self.stop.is_set():
            raise ValueError("已暂停")
        if self.settings_changed is not None and self.settings_changed.is_set():
            raise ValueError("已暂停本轮，接待配置正在更新")

    def _should_yield_to_user(self) -> bool:
        return bool(self.scheduler.cfg.yield_to_user) and self.win is not None and user_in_target(self.win)

    def press(self, x: int, y: int, token=None, compat: bool = False):
        self._check_input_allowed()
        self.check_dpi()
        yield_to_user = bool(self.scheduler.cfg.yield_to_user)
        if compat:
            from .paste import foreground_click
            return foreground_click(self.win, x, y, yield_to_user=yield_to_user)
        return click(self.win, x, y, token, yield_to_user=yield_to_user)

    def _draft_is_clean(self, img) -> bool:
        draft = self.area(img, "draft")
        if blank(draft, self.reference):
            return True
        return not self.vision.read(draft, min_score=0.60).strip()

    def _ensure_draft_clean(self, img, engine, *, compat: bool, name: str | None = None, history=None):
        if blank(self.area(img, "draft"), self.reference):
            return img, True
        if not engine.cfg.auto_clear_draft:
            return img, False
        self._check_input_allowed()
        self.check_dpi()
        yield_to_user = bool(self.scheduler.cfg.yield_to_user)
        dx, dy = self.center("draft")
        if compat:
            from .paste import clear_target_draft
            clear_target_draft(self.win, dx, dy, yield_to_user=yield_to_user)
        else:
            clear_draft(self.win, dx, dy, yield_to_user=yield_to_user)
        time.sleep(0.06)
        fresh = self.verify(name, history) if name is not None else self.frame()
        return fresh, self._draft_is_clean(fresh)

    def center(self, key: str) -> tuple[int, int]:
        x, y, r, b = self.boxes[key]
        return (x + r) // 2, (y + b) // 2

    def candidates(self) -> dict:
        return self.scan(self.frame())

    def scan(self, img, report=None) -> dict:
        row = self.boxes["row"]
        pitch = row[3] - row[1]
        seen: dict[str, list] = {}
        visible_names: list[str] = []
        for i in range(self.rows):
            if row[3] + i * pitch > img.height:
                break
            def cell(key: str):
                x, y, r, b = self.boxes[key]
                return img.crop((x, y + i * pitch, r, b + i * pitch))
            badge_area = cell("badge")
            badge = self.vision.badge(badge_area) if self.dpi is None else self.vision.badge(badge_area, dpi=self.dpi)
            try:
                name = clean_ocr_contact_name(self.vision.read(cell("name")))
            except ValueError:
                continue
            if name:
                visible_names.append(name)
            canonical=self.scheduler.resolve_candidate(name)
            if report is not None:
                report.append(f"第 {i+1} 行　{name or '未读出备注'}　数字角标 {badge or '无'}　{('可匹配 '+canonical) if canonical else '跳过'}")
            if canonical:
                seen.setdefault(canonical, []).append((badge, (row[0] + row[2]) // 2, (row[1] + row[3]) // 2 + i * pitch))
        by_key = {}
        for name in seen:
            key = contact_key(name)
            by_key[key] = by_key.get(key, 0) + 1
        self._visible_contacts = visible_names
        self._ambiguous_visible_keys = {contact_key(n) for n, rows in seen.items()
                                        if len(rows) > 1 or by_key[contact_key(n)] > 1}
        return {n: v[0] for n, v in seen.items() if len(v) == 1 and v[0][0]
                and contact_key(n) and contact_key(n) not in self._ambiguous_visible_keys}

    def _matches_verified_title(self, title: str, name: str) -> bool:
        if not title.strip() or "…" in title or ".." in title:
            return False
        if self.scheduler.cfg.reception_mode == "all" and contact_key(name) in self._ambiguous_visible_keys:
            return title.strip() == name.strip()
        return title_matches(title, name)

    def verify(self, name: str, history: ChatSignature | tuple | bytes | None = None):
        img = self.frame()
        cur_title = self.title(img)
        if not cur_title and history is None and not self.stop.is_set():
            time.sleep(0.25)
            img = self.frame()
            cur_title = self.title(img)
        if cur_title and not self.scheduler.is_group_title(cur_title) and not self._matches_verified_title(cur_title, name):
            compact = _compact_ink(self.area(img, "title")) if hasattr(img, "crop") and "title" in self.boxes else None
            if compact is not None and compact.height <= 54 and compact.width <= max(240, compact.height * 6):
                try:
                    retry_title = self.vision.read(compact, single=True, min_score=0.68)
                except (TypeError, ValueError):
                    retry_title = ""
                if retry_title and not self.scheduler.is_group_title(retry_title) and self._matches_verified_title(retry_title, name):
                    cur_title = retry_title
        if self.scheduler.is_group_title(cur_title):
            raise ValueError(f"检测到群聊标题「{cur_title}」，已拦截跳过")
        if not self._matches_verified_title(cur_title, name):
            send_ok = self.has_send_button(img) if not cur_title else None
            if not cur_title and send_ok is False:
                raise ValueError(f"当前聊天标题「」与目标「{name}」不一致（右栏为空白或未切换到该会话，请点开任一会话或开启兼容模式）")
            raise ValueError(f"当前聊天标题「{cur_title}」与目标「{name}」不一致")
        if history is not None:
            area = self.area(img, "chat")
            if isinstance(history, bytes) and history == area.tobytes():
                return img  # Compatibility for callers that still hold a legacy frame.
            current = self.chat_signature(area)
            if isinstance(history, bytes):
                try:
                    history = self.chat_signature(Image.frombytes(area.mode, area.size, history))
                except ValueError:
                    raise ChatChanged(img, current, 0) from None
            elif isinstance(history, tuple) and len(history) == 2:
                history = ChatSignature(*history)
            added = current.added_incoming(history) if isinstance(history, ChatSignature) else 0
            if current != history or added:
                raise ChatChanged(img, current, added)
        return img

    def _wait_human_delay(self, seconds: float) -> None:
        deadline = time.monotonic() + max(0.0, seconds)
        while time.monotonic() < deadline:
            self._check_input_allowed()
            if self._should_yield_to_user():
                raise ValueError("检测到你正在使用聊天窗口，已让出操作")
            time.sleep(min(0.2, max(0.02, deadline - time.monotonic())))

    def process(self, name: str, candidate, engine: ReplyEngine, scheduler: SessionScheduler, send: bool = False) -> ProcessOutcome:
        original = UNKNOWN_CUSTOMER_TEXT
        self.cancel_open_retry()
        try:
            self._check_input_allowed()
            token = None
            img = self.frame()
            observed = self.scan(img).get(name)
            if not observed or observed[0] != candidate[0]:
                return ProcessOutcome("retry", name, reason="候选状态已变化，重新排队")
            compat = engine.cfg.compatibility_paste is True
            img, clean = self._ensure_draft_clean(img, engine, compat=compat)
            if not clean:
                return ProcessOutcome("retry", name, reason="当前输入框有未发送草稿，暂不切换会话")
            observed = self.scan(img).get(name)
            if not observed or observed[0] != candidate[0]:
                return ProcessOutcome("retry", name, reason="候选状态已变化，重新排队")
            count, x, y = observed
            fresh = self.frame()
            fresh, clean = self._ensure_draft_clean(fresh, engine, compat=compat)
            if not clean:
                return ProcessOutcome("retry", name, reason="当前输入框有未发送草稿，暂不切换会话")
            if fresh.crop((0, 0, self.boxes["chat"][0], fresh.height)).tobytes() != img.crop(
                    (0, 0, self.boxes["chat"][0], img.height)).tobytes():
                fresh_cand = self.scan(fresh).get(name)
                if not fresh_cand or fresh_cand[0] != count:
                    return ProcessOutcome("retry", name, reason="左侧列表刚刷新，重新排队")
                count, x, y = fresh_cand
            token = self.press(x, y, token, compat=True) if compat else self.press(x, y, token)
            time.sleep(0.20)
            img = self.verify(name)
            if not self.has_send_button(img):
                return ProcessOutcome("ignored", name, reason="未检测到文字发送按钮（疑似非会话页面），已跳过")
            return self._record_open_retry(self._handle_verified_chat(name, img, count, engine, scheduler, send=send))
        except ValueError as exc:
            err = str(exc)
            if _manual_yield(err):
                return ProcessOutcome("retry", name, original, reason=err)
            engine.store.pause_session(name, err, original, platform="im")
            return ProcessOutcome("error", name, original, reason=err, need_popup=True)

    def open_chat_snapshot(self, img=None):
        """Inspect a visible chat without granting authorization to reply."""
        if img is None:
            img = self.frame()
        if not self.has_send_button(img):
            return None
        try:
            cur_title = clean_ocr_contact_name(self.title(img))
        except ValueError:
            return None
        if not cur_title or "…" in cur_title or ".." in cur_title or self.scheduler.is_group_title(cur_title):
            return None
        canonical = self.scheduler.resolve_candidate(cur_title)
        if canonical and self.scheduler.cfg.reception_mode == "all":
            matched = [item for item in self._visible_contacts if title_matches(cur_title, item)]
            if len(matched) > 1:
                return None
            if matched:
                canonical = self.scheduler.resolve_candidate(matched[0])
            if canonical and any(
                title_matches(cur_title, paused["contact"]) or title_matches(canonical, paused["contact"])
                for paused in self.scheduler.store.list_paused_sessions()
            ):
                return None
        if (not canonical or contact_key(canonical) in self._ambiguous_visible_keys
                or not self._matches_verified_title(cur_title, canonical)):
            return None
        signature = self.chat_signature(self.area(img, "chat"))
        trailing_in = 0
        for message in reversed(signature.messages):
            if message.side != "in" or message.crop is None:
                break
            trailing_in += 1
        return canonical, signature, trailing_in

    def authorize_open_followup(self, name: str, count: int, baseline: ChatSignature, current: ChatSignature) -> bool:
        self.cancel_open_retry()
        if (count <= 0 or not isinstance(baseline, ChatSignature) or not isinstance(current, ChatSignature)
                or current.added_incoming(baseline) != count or contact_key(name) in self._ambiguous_visible_keys
                or not self.scheduler.is_contact_allowed(name)[0]):
            return False
        self._open_retry = (name, count, current)
        return True

    def process_open_chat(self, name: str, count: int, engine: ReplyEngine, scheduler: SessionScheduler,
                          send: bool = False, *, history: ChatSignature | None = None) -> ProcessOutcome:
        previous = self._open_retry
        self.cancel_open_retry()
        if history is None or previous is None or not title_matches(previous[0], name):
            return ProcessOutcome("ignored", name, reason="当前会话未获得未读角标授权")
        _, previous_count, previous_history = previous
        added = history.added_incoming(previous_history)
        if (history != previous_history and not added) or count != previous_count + added:
            return ProcessOutcome("retry", name, reason="当前会话的新消息批次已变化，等候新的数字角标")
        original = UNKNOWN_CUSTOMER_TEXT
        try:
            if self._should_yield_to_user():
                return ProcessOutcome("retry", name, reason="检测到你正在使用聊天窗口，已让出操作")
            img = self.verify(name, history)
            if not self.has_send_button(img):
                return ProcessOutcome("ignored", name, reason="未检测到文字发送按钮（疑似非会话页面），已跳过")
            compat = engine.cfg.compatibility_paste is True
            img, clean = self._ensure_draft_clean(img, engine, compat=compat, name=name, history=history)
            if not clean:
                return ProcessOutcome("retry", name, reason="当前输入框有未发送草稿，暂不自动回复")
            return self._record_open_retry(self._handle_verified_chat(name, img, count, engine, scheduler, send=send))
        except ChatChanged as exc:
            if exc.added and blank(self.area(exc.frame, "draft"), self.reference):
                return self._record_open_retry(ProcessOutcome("retry", name, original, reason=str(exc),
                                                             retry_chat=(count + exc.added, exc.signature)))
            return ProcessOutcome("retry", name, original, reason=str(exc))
        except ValueError as exc:
            err = str(exc)
            if _manual_yield(err):
                return ProcessOutcome("retry", name, original, reason=err)
            engine.store.pause_session(name, err, original, platform="im")
            return ProcessOutcome("error", name, original, reason=err, need_popup=True)

    def _record_open_retry(self, outcome: ProcessOutcome) -> ProcessOutcome:
        if outcome.retry_chat:
            self._open_retry = (outcome.contact, *outcome.retry_chat)
        return outcome

    def cancel_open_retry(self) -> None:
        self._open_retry = None

    def _extract_history(self, chat_area, prior) -> list[dict[str, str]]:
        turns: list[dict[str, str]] = []
        for message in prior[-6:]:
            if message.text_pixels is None:
                continue
            try:
                txt = self.vision.read(crop_bubble(chat_area, message.shape), min_score=0.60).strip()
            except ValueError:
                continue
            if txt:
                turns.append({"role": "user" if message.side == "in" else "assistant", "content": txt})
        return turns

    @staticmethod
    def _encode_jpeg_b64(img) -> str:
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=85)
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def _has_recall_notice(self, chat_area, history: ChatSignature) -> bool:
        scale = (self.dpi or 96) / 96
        bubbles = [m.crop for m in history.messages if m.shape[2] and m.crop is not None]
        bottom = chat_area.height
        top = max(0, bubbles[-1][3] - round(8 * scale)) if bubbles else max(0, bottom - round(160 * scale))
        left, right = round(chat_area.width * .18), round(chat_area.width * .82)
        sample = chat_area.crop((left, top, right, bottom)).convert("RGB")
        background = tuple(np.median(np.asarray(sample)[::4, ::4], axis=(0, 1)).astype(int))
        for x, y, r, b in bubbles:
            rect = (max(0, x - left), max(0, y - top), min(sample.width, r - left), min(sample.height, b - top))
            if rect[0] < rect[2] and rect[1] < rect[3]:
                sample.paste(background, rect)
        try:
            return bool(_RECALL_NOTICE_RE.search(normalize_ocr_text(self.vision.read(sample, min_score=0.68))))
        except ValueError:
            return False

    def _recheck_unread_tail(self, name: str, count: int, previous: ChatSignature) -> ProcessOutcome | None:
        if self.stop is not None and self.stop.is_set():
            return ProcessOutcome("retry", name, reason="已暂停")
        time.sleep(0.35)
        refreshed = self.verify(name)
        chat_area = self.area(refreshed, "chat")
        history = self.chat_signature(chat_area)
        candidate = self.scan(refreshed).get(name)
        if contact_key(name) in self._ambiguous_visible_keys:
            return None
        retry_reason = "聊天内容或未读角标刚更新，重新核对"
        if candidate and _has_incoming_tail(history, candidate[0]):
            return ProcessOutcome("retry", name, reason=retry_reason)
        if self._has_recall_notice(chat_area, history):
            return ProcessOutcome("ignored", name, reason="对方已撤回消息，无需回复")
        if not candidate and _has_incoming_tail(history, count):
            # Opening a chat also clears its badge. Keep retry authorization only for proven arrivals.
            retry_chat = (count, history) if history.added_incoming(previous) == count else None
            return ProcessOutcome("retry", name, reason=retry_reason, retry_chat=retry_chat)
        if candidate and history.messages == previous.messages[:len(history.messages)]:
            removed = len(previous.messages) - len(history.messages)
            if _has_incoming_tail(previous, removed):
                return ProcessOutcome("retry", name, reason=retry_reason)
        tail = history.messages[-1] if history.messages else None
        if not candidate and (tail is None or (tail.side == "out" and tail.shape[2] and tail.crop is not None)):
            return ProcessOutcome("ignored", name, reason="对方已撤回消息，无需回复")
        return None

    def _handle_verified_chat(self, name: str, img, count: int, engine: ReplyEngine, scheduler: SessionScheduler, send: bool = False) -> ProcessOutcome:
        original = UNKNOWN_CUSTOMER_TEXT
        reserved = False
        pending_todo = None
        recorded_todo = None
        dedup = {}
        try:
            self._check_input_allowed()
            token = None
            compat = engine.cfg.compatibility_paste is True
            chat_area = self.area(img, "chat")
            history = self.chat_signature(chat_area)
            if not _has_incoming_tail(history, count):
                outcome = self._recheck_unread_tail(name, count, history)
                if outcome is not None:
                    return outcome
                raise ValueError("未读数量与可见左侧气泡不一致，或仍有非文字内容方向不明，转人工核实")
            selected = history.messages[-count:]
            vision_enabled = bool(
                engine.cfg.models.enabled and engine.cfg.models.vision_enabled
                and (engine.cfg.models.vision_api_key or engine.cfg.models.api_key).strip()
            )
            media_mode = vision_enabled or bool(engine.cfg.models.media_fallback_reply.strip())
            scale = (self.dpi or 96) / 96
            visible_media = [m for m in selected if m.text_pixels is None]
            if visible_media and not media_mode:
                raise ValueError("最新消息含非文字内容（疑似图片/语音/卡片），转人工核实")
            prior = history.messages[:-count]
            if (len(visible_media) == count and prior and prior[-1].side == "in"
                    and prior[-1].text_pixels is not None
                    and 0 <= visible_media[0].crop[1] - prior[-1].crop[3] <= 8 * scale):
                # A visually adjacent caption can share the media's unread item.
                selected = (prior[-1], *selected)
                prior = prior[:-1]
            texts = []
            media = []
            quote_context = []
            voice_count = 0
            for index, message in enumerate(selected, start=1):
                if message.text_pixels is None:
                    media.append(message)
                    continue
                try:
                    txt = self.vision.read(crop_bubble(chat_area, message.shape), min_score=0.68).strip()
                    if not txt:
                        if media_mode:
                            media.append(message)
                            continue
                        raise ValueError("气泡内没有清晰可识别文字")
                except ValueError as exc:
                    if media_mode:
                        m_prev = re.search(r"初步「([^」]*)」", str(exc))
                        preview = (m_prev.group(1) if m_prev else "").strip()
                        if _VOICE_BUBBLE_RE.fullmatch(preview):
                            voice_count += 1
                            continue
                        if m_prev and not preview:
                            media.append(message)
                            continue
                        if vision_enabled and message.shape[2] >= 120 * scale and message.shape[3] >= 54 * scale:
                            media.append(message)
                            continue
                    raise ValueError(f"第 {index} 条客户气泡识别异常：{exc}") from exc
                if media_mode and _VOICE_BUBBLE_RE.fullmatch(txt):
                    voice_count += 1
                    continue
                texts.append(txt)
                if message.quote_crop is not None:
                    try:
                        quoted = self.vision.read(chat_area.crop(message.quote_crop), min_score=0.68).strip()
                    except ValueError:
                        quoted = ""
                    if quoted:
                        quote_context.append({"role": "user", "content": f"第 {index} 条消息引用：{quoted}"})
            image_b64 = None
            if media:
                crops = [chat_area.crop(message.crop).convert("RGB") for message in media]
                gap = 10
                width = max(crop.width for crop in crops)
                height = sum(crop.height for crop in crops) + gap * (len(crops) - 1)
                combined = Image.new("RGB", (width, height), "white")
                offset = 0
                for crop in crops:
                    if offset:
                        divider = offset + gap // 2
                        combined.paste("#E5E7EB", (0, divider, width, divider + 1))
                        offset += gap
                    combined.paste(crop, (0, offset))
                    offset += crop.height
                image_b64 = self._encode_jpeg_b64(combined)
            if media and texts:
                try:
                    media_text = self.vision.read(combined, min_score=0.68).strip()
                except ValueError:
                    media_text = ""
                if media_text:
                    texts.append(media_text)
            customer_text = "\n".join(texts)
            voice_only = bool(not customer_text and not media and voice_count)
            if voice_only:
                customer_text = "对方发来一条聊天窗口语音消息（当前无法直接收听语音）。请不要输出 [NEED_HUMAN]，用25字以内自然亲切的口吻礼貌回应并请对方改发文字说明需求。"
                original = "[语音消息]"
            else:
                original = customer_text or PURE_MEDIA_TEXT
            if ((media or voice_count) and not texts) or (texts and any(m.side == "out" for m in prior)):
                dedup["dedup_key"] = _media_dedup_key(history, count)
            ctx_history = self._extract_history(chat_area, prior)
            ctx_history.extend(quote_context)
            extra = {}
            if ctx_history:
                extra["history"] = ctx_history
            if image_b64:
                extra["image_b64"] = image_b64
            if send:
                extra["defer_night_todo"] = True
            decision = engine.decide(name, customer_text, platform="im", preview=not send, **extra, **dedup)
            voice_handoff = (
                decision.source == "handoff_soothing"
                or (decision.action == "handoff" and decision.source != "night_mode"
                    and not decision.reason.startswith(("该客户连续自动回复已达", "已达每小时", "已达每日")))
            )
            if voice_only and voice_handoff:
                fallback_voice = engine.cfg.models.media_fallback_reply.strip()
                if fallback_voice:
                    from core.session import DecisionResult
                    decision = DecisionResult("reply", fallback_voice, "语音消息自动引导发文字", "media_fallback")
            if not send and decision.action in ("ignore","handoff"):
                return ProcessOutcome("preview",name,original,reason=decision.reason,source=decision.source)
            if send and decision.night_todo_reason:
                pending_todo = decision
            if send and decision.action in ("ignore", "handoff"):
                self.verify(name, history)
            if decision.action == "ignore":
                engine.commit_decision(name, original, decision, platform="im", **dedup)
                return ProcessOutcome("ignored", name, original, reason=decision.reason, source=decision.source)
            if decision.action == "handoff":
                engine.record_night_todo(name, original, decision)
                engine.commit_decision(name, original, decision, platform="im", **dedup)
                return ProcessOutcome("handoff", name, original, reason=decision.reason, source=decision.source, need_popup=decision.need_popup)
            if not send:
                tag = "夜间安抚" if decision.action == "night_handoff" else decision.source.upper()
                return ProcessOutcome("preview", name, original, decision.reply_text, f"预演[{tag}]：{decision.reason}", decision.source)
            delay = scheduler.next_human_delay()
            if delay > 0:
                self._wait_human_delay(delay)
            if self._should_yield_to_user():
                raise ValueError("检测到你正在使用聊天窗口，已让出操作")
            current = self.verify(name, history)
            current, clean = self._ensure_draft_clean(current, engine, compat=compat, name=name, history=history)
            if not clean:
                raise ValueError("准备输入前检测到人工草稿，已中止发送")
            reply = single_line_reply(decision.reply_text)
            if not exact_reply(reply, reply):
                raise ValueError("拟发送话术缺少可核对的正文，已转人工")
            if pending_todo:
                engine.record_night_todo(name, original, pending_todo)
                if engine.cfg.continue_after_handoff:
                    recorded_todo = pending_todo
                pending_todo = None
                # Disk writes can take time. Reconfirm the frame before reserving.
                current = self.verify(name, history)
                current, clean = self._ensure_draft_clean(current, engine, compat=compat, name=name, history=history)
                if not clean:
                    raise ValueError("登记待办后检测到人工草稿，已中止发送")
            self._check_input_allowed()
            if not engine.store.reserve_send(name,original,platform="im",in_flight=True, **dedup):
                return ProcessOutcome("ignored",name,original,reason="此消息已有记录或会话已暂停")
            reserved = True
            token = self.press(*self.center("draft"), token, compat=True) if compat else self.press(*self.center("draft"), token)
            time.sleep(0.06)
            current = self.verify(name, history)
            if not (self._draft_is_clean(current) if engine.cfg.auto_clear_draft else blank(self.area(current, "draft"), self.reference)):
                raise ValueError("点击输入框后画面异常，已中止")
            self._check_input_allowed()
            yield_to_user = bool(self.scheduler.cfg.yield_to_user)
            copied_draft = None
            if compat:
                from .paste import paste_into_target
                def verify_empty():
                    self._check_input_allowed()
                    if not blank(self.area(self.verify(name,history),"draft"),self.reference):
                        raise ValueError("兼容粘贴前发现草稿，已保留现场")
                try:
                    copied_draft = paste_into_target(self.win,token,reply,verify_empty,yield_to_user=yield_to_user)
                except ValueError as exc:
                    if not str(exc).startswith(("剪贴板含图片", "剪贴板正被占用", "剪贴板内容无法完整备份", "无法完整读取剪贴板格式")):
                        raise
                    verify_empty()
                    self.check_dpi()
                    type_text(self.win, reply, token, yield_to_user=yield_to_user)
            else:
                self.check_dpi()
                type_text(self.win, reply, token, yield_to_user=yield_to_user)
            time.sleep(0.14)
            current = self.verify(name, history)
            draft = self.area(current, "draft")
            if isinstance(copied_draft, str) and copied_draft.strip():
                # Normalization removes punctuation, including decimal points. Preserve significant tokens.
                if (normalize_ocr_text(copied_draft) != normalize_ocr_text(reply)
                        or not exact_reply(copied_draft.casefold(), reply.casefold())
                        or blank(draft, self.reference)):
                    raise ValueError("复制读回的草稿与拟发送内容不一致，已保留现场待人工确认")
            else:
                draft_ocr = self.vision.read(draft, min_score=0.72)
                draft_matches = exact_reply(draft_ocr, reply)
                if not draft_matches and not self.stop.is_set():
                    time.sleep(0.50)
                    if self.stop.is_set():
                        raise ValueError("已暂停")
                    if self._should_yield_to_user():
                        raise ValueError("检测到你正在使用聊天窗口，已让出操作")
                    second = self.verify(name, history)
                    second_draft = self.area(second, "draft")
                    if same_draft_frame(second_draft, draft):
                        draft_ocr = self.vision.read(second_draft, min_score=0.72)
                        draft_matches = exact_reply(draft_ocr, reply)
                        if draft_matches:
                            current = second
                if not draft_matches:
                    raise ValueError(f"输入框草稿核对不一致（识别为「{draft_ocr[:30]}」），已保留现场待人工确认")
            if not self.has_send_button(current):
                raise ValueError("发送按钮已变化，已中止发送")
            last = self.verify(name, history)
            if not same_draft_frame(self.area(last, "draft"), self.area(current, "draft")):
                raise ValueError("提交前草稿画面发生变动，已中止发送")
            if self.area(last, "send").tobytes() != self.area(current, "send").tobytes():
                raise ValueError("提交前发送按钮画面发生变动，已中止发送")
            self._check_input_allowed()
            if compat:
                self.press(*self.center("send"), token, compat=True)
            else:
                self.press(*self.center("send"), token)
            time.sleep(0.22)
            after = self.verify(name)
            after_chat = self.area(after, "chat")
            after_bubbles = self.bubbles(after_chat)
            if (not after_bubbles or after_bubbles[-1][-1] != "out" or not blank(self.area(after, "draft"), self.reference)) and not self.stop.is_set():
                time.sleep(0.20)
                after = self.verify(name)
                after_chat = self.area(after, "chat")
                after_bubbles = self.bubbles(after_chat)
            if not after_bubbles or after_bubbles[-1][-1] != "out" or not blank(self.area(after, "draft"), self.reference):
                raise ValueError("发送后未看到绿色回显或输入框未清空，请人工核实是否已发出")
            echo_ocr = self.vision.read(crop_bubble(after_chat, after_bubbles[-1]), min_score=0.72)
            if not echo_matches(echo_ocr, reply):
                raise ValueError(f"发送回显文字核对偏差较大（识别为「{echo_ocr[:30]}」），请人工核实")
            chat_after_reply = chat_signature(after_chat, after_bubbles, self.dpi or 96)
            decision.reply_text = reply
            engine.commit_decision(name, original, decision, platform="im", **dedup)
            return ProcessOutcome("night_handoff" if decision.action == "night_handoff" else "replied",
                                  name, original, reply, decision.reason, decision.source,
                                  need_popup=decision.need_popup,
                                  chat_after_reply=chat_after_reply)
        except ValueError as exc:
            err = str(exc)
            if not reserved and not recorded_todo and isinstance(exc, ChatChanged):
                if exc.added and blank(self.area(exc.frame, "draft"), self.reference):
                    return ProcessOutcome("retry", name, original, reason=err, retry_chat=(count + exc.added, exc.signature))
                return ProcessOutcome("retry", name, original, reason=err)
            if pending_todo:
                engine.record_night_todo(name, original, pending_todo)
            todo = pending_todo or recorded_todo
            if not reserved and todo:
                handoff = replace(todo, action="handoff", reply_text="", reason=err)
                engine.commit_decision(name, original, handoff, platform="im", **dedup)
                return ProcessOutcome("handoff", name, original, reason=err, source=handoff.source)
            if _manual_yield(err) and (not reserved or err in ("检测到人工移动鼠标，已让出该会话", "聊天窗口点击位置被遮挡，已让出该会话")):
                return ProcessOutcome("retry", name, original, reason=err)
            engine.store.pause_session(name, err, original, platform="im", **dedup)
            return ProcessOutcome("error", name, original, reason=err, need_popup=True)
        finally:
            if reserved:
                engine.store.release_send(name)


