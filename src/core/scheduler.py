from __future__ import annotations
import difflib, random, re, unicodedata
from core.config import AppConfig
from core.store import StateStore

GROUP_TITLE_PATTERN = re.compile(r"[（(]\s*\d+\s*[）)]\s*$")

def identity(text):
    return "".join(unicodedata.normalize("NFKC",text).split()).casefold()

def contact_key(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    # Emoji presentation selectors are marks (Mn), while ZWJ is a format character (Cf).
    key = "".join(char for char in normalized if not char.isspace()
                  and not unicodedata.category(char).startswith(("S", "C"))
                  and char not in "\ufe0e\ufe0f")
    key = re.sub(r"\.{2,}$", "", key)
    stripped = key.lstrip(".'\"`|·•,、:：").rstrip("'\"`|·•,、:：")
    return stripped if any(char.isalnum() for char in stripped) else key


def fuzzy_contact_match(left: str, right: str) -> bool:
    """Allow single-character OCR drops or swaps on longer names without merging numeric suffixes."""
    if not left or not right:
        return False
    if left == right:
        return True
    if min(len(left), len(right)) < 6 or abs(len(left) - len(right)) > 1:
        return False
    if [char for char in left if char.isdigit()] != [char for char in right if char.isdigit()]:
        return False
    return difflib.SequenceMatcher(None, left, right).ratio() >= 0.88


class SessionScheduler:
    def __init__(self, cfg: AppConfig, store: StateStore) -> None:
        self.cfg, self.store, self.consecutive_failures = cfg, store, 0

    def update_config(self, cfg: AppConfig) -> None:
        self.cfg = cfg

    @staticmethod
    def is_group_title(title: str) -> bool:
        return bool(GROUP_TITLE_PATTERN.search((title or "").strip()))

    def is_contact_allowed(self, contact: str) -> tuple[bool, str]:
        name = (contact or "").strip()
        if not name:
            return False, "会话标题为空"
        if self.is_group_title(name):
            return False, f"检测到群聊特征「{name}」，已跳过"
        if "…" in name or "..." in name or name.endswith(".."):
            return False,"备注显示不完整"
        for blocked in self.cfg.blocked_contacts:
            if blocked and identity(blocked) in identity(name):
                return False, f"命中黑名单「{blocked}」，已跳过"
        if self.store.is_paused(name):
            return False, "该客户在暂停名单中"
        if self.cfg.reception_mode == "whitelist":
            if not self.cfg.whitelist_contacts:
                return False, "白名单为空"
            key = contact_key(name)
            if not key or not any(contact_key(entry) == key for entry in self.cfg.whitelist_contacts):
                return False, f"「{name}」不在白名单内"
        return True, "允许处理"

    def resolve_candidate(self, raw):
        if not raw or self.is_group_title(raw) or any(identity(b) in identity(raw) for b in self.cfg.blocked_contacts if b):
            return None
        if self.cfg.reception_mode != "whitelist":
            return raw if self.is_contact_allowed(raw)[0] else None
        observed = contact_key(raw)
        if not observed:
            return None
        entries = [(name, contact_key(name)) for name in self.cfg.whitelist_contacts]
        if raw.rstrip().endswith(("…", "..")):
            if len(observed) < 4:
                return None
            matches = [name for name, key in entries if key.startswith(observed)]
        else:
            matches = [name for name, key in entries if key == observed]
            if not matches:
                matches = [
                    name for name, key in entries
                    if len(key) >= 4 and key != identity(name)
                    and ((observed.startswith(key) and len(observed) - len(key) <= 4 and observed[len(key):].isascii())
                         or (observed.endswith(key) and len(observed) - len(key) <= 4 and observed[:-len(key)].isascii()))
                ]
            if not matches and len(observed) >= 5:
                matches = [name for name, key in entries if fuzzy_contact_match(key, observed)
                           or (len(key) == len(observed) and sum(a != b for a, b in zip(key, observed)) == 1)]
        if len(matches) == 1 and self.is_contact_allowed(matches[0])[0]:
            return matches[0]
        return None

    def next_human_delay(self) -> float:
        lo, hi = self.cfg.human_delay_seconds_range
        return float(lo) if hi <= lo else round(random.uniform(lo, hi), 2)

    def record_success(self) -> None:
        self.consecutive_failures = 0

    def record_failure(self) -> tuple[bool, int]:
        self.consecutive_failures += 1
        return self.consecutive_failures >= self.cfg.max_consecutive_failures, self.consecutive_failures

class DebounceQueue:
    def __init__(self, delay: float) -> None:
        self.delay, self.items = max(1.0, float(delay)), {}
        self.retry_after: dict[str, float] = {}
    def set_delay(self, delay: float) -> None:
        self.delay = max(1.0, float(delay))
    def scan(self, visible: dict[str, object], now: float) -> None:
        for n in list(self.items.keys() - visible.keys()):
            del self.items[n]
        for n, m in visible.items():
            if n not in self.items or self.items[n][0] != m:
                self.items[n] = (m, now + self.delay)

    def defer(self, name: str, until: float) -> None:
        self.retry_after[name] = max(until, self.retry_after.get(name, until))

    def ready(self, now: float, *, preferred: str | None = None) -> str | None:
        self.retry_after = {name: until for name, until in self.retry_after.items() if until > now}
        if preferred is not None:
            entry = self.items.get(preferred)
            return preferred if entry and entry[1] <= now and preferred not in self.retry_after else None
        due = [(dl, n) for n, (_, dl) in self.items.items() if dl <= now and n not in self.retry_after]
        return min(due)[1] if due else None

