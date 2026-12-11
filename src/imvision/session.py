import re
import unicodedata
from dataclasses import dataclass


def compact(text):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text).casefold())


GREET = re.compile(r"^(?:你好|您好|在吗|有人吗)+")
COURTESY = re.compile(r"^(?:请问一下|请问|请教一下|想问一下)")
# Keep unmatched business terms visible; a keyword alone cannot cover a new intent.
COMMON = re.compile(r"什么时候|几天|多少|什么|怎么|几点|请问|可以|是否|支持|你们|你家|的是|的是哪家|哪家|用的|用|开|能|是|的")
STOCK = ("库存", "现货", "有货", "保证到货", "赔偿", "赔付")


@dataclass(frozen=True)
class Event:
    kind: str
    text: str
    original: str


def faq_for(text, rules):
    clean = COURTESY.sub("", compact(text))
    body = GREET.sub("", clean) or clean
    candidates = []
    for rule in rules:
        keys = sorted({compact(k) for k in rule.keys} - {""}, key=len, reverse=True)
        hits = [k for k in keys if (body == k if rule.mode == "完全匹配" else k in body)]
        if not hits:
            continue
        covered = [False] * len(body)
        for key in hits:
            for match in re.finditer(re.escape(key), body):
                covered[match.start():match.end()] = [True] * len(key)
        remainder = "".join(c for i, c in enumerate(body) if not covered[i])
        remainder = re.sub(r"(吗|呢|呀|啊|么|谢谢)+$", "", remainder)
        if COMMON.sub("", remainder):
            continue
        candidates.append((rule.priority, -len(hits[0]), rule.reply))
    if not candidates:
        return None
    candidates.sort()
    top = candidates[0]
    return top[2] if all(answer == top[2] for p, n, answer in candidates if (p, n) == top[:2]) else None


class Session:
    def __init__(self, settings):
        self.settings = settings
        self.resume()

    def resume(self):
        self.paused = False
        self.pending = []
        self.due = None
        self.count = 0

    def handoff(self, reason, original=None):
        event = Event("human", reason, "\n".join(self.pending) if original is None else original)
        self.paused = True
        self.pending.clear()
        self.due = None
        return event

    def receive(self, text, now):
        if self.paused or not text.strip():
            return None
        self.pending.append(text)
        joined = compact("".join(self.pending))
        for rule in self.settings.risks:
            if any(compact(k) in joined for k in rule.keys):
                return self.handoff(f"{rule.category} · {rule.reason}")
        if any(word in joined for word in STOCK):
            return self.handoff("库存或赔付需要人工核实")
        if self.count >= self.settings.max_auto_replies_per_session:
            return self.handoff("已达到本会话连续回复上限")
        self.due = now + self.settings.debounce_seconds
        return None

    def tick(self, now):
        if self.due is None or now < self.due or self.paused:
            return None
        original = "\n".join(self.pending)
        parts = [p for line in self.pending for p in re.split(r"[，。！？；、,!?;\n]+", line) if compact(p)]
        useful = [p for p in parts if not GREET.fullmatch(compact(p))] or parts
        answers = {faq_for(p, self.settings.faq) for p in useful}
        if None in answers or len(answers) != 1:
            return self.handoff("话术未完整覆盖问题，尚未连接云端" if self.settings.ai_fallback_enabled else "话术未完整覆盖问题，云端兜底已关闭")
        reply = answers.pop()
        if any(word in compact(reply) for word in STOCK) or "[NEED_HUMAN]" in reply:
            return self.handoff("候选话术涉及承诺或要求转人工，请核实")
        self.count += 1
        self.pending.clear()
        self.due = None
        return Event("faq", reply, original)
