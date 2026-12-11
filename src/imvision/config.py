import csv
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class FAQ:
    keys: tuple[str, ...]
    mode: str
    reply: str
    priority: int


@dataclass(frozen=True)
class Risk:
    keys: tuple[str, ...]
    category: str
    reason: str


@dataclass(frozen=True)
class Settings:
    debounce_seconds: float
    max_auto_replies_per_session: int
    enable_sound_alert: bool
    enable_topmost_popup: bool
    ai_fallback_enabled: bool
    ai_system_prompt: str
    faq: tuple
    risks: tuple


def read_rules(path, headers, convert):
    rules = []
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.reader(stream, strict=True)
            if next(rows, None) != headers.split(","):
                raise ValueError(f"{path.name} 第 1 行表头与模板不一致")
            for row in rows:
                if not row:
                    continue
                try:
                    words, a, b, c = (v.strip() for v in row)
                    keys = tuple(k.strip() for k in words.split("|"))
                    if not all((*keys, a, b, c)):
                        raise ValueError("含空字段或空关键词")
                    rules.append(convert(keys, a, b, c))
                except ValueError as exc:
                    raise ValueError(f"{path.name} 第 {rows.line_num} 行，请检查四列内容：{exc}") from exc
    except (csv.Error, UnicodeError, OSError) as exc:
        raise ValueError(f"无法读取 {path.name}，请检查文件及 UTF-8 编码") from exc
    if not rules:
        raise ValueError(f"{path.name} 至少需要一条规则")
    return tuple(rules)


def faq_row(keys, mode, reply, priority):
    if mode not in ("包含", "完全匹配"):
        raise ValueError("模式应为包含或完全匹配")
    if not priority.isdecimal() or int(priority) < 1:
        raise ValueError("优先级应为正整数")
    return FAQ(keys, mode, reply, int(priority))


def risk_row(keys, category, reason, pause):
    if pause != "是":
        raise ValueError("高风险会话的暂停选项应为“是”")
    return Risk(keys, category, reason)


def load(folder: Path):
    try:
        data = json.loads((folder / "config.json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise ValueError("config.json 无法读取，请恢复模板或检查格式") from exc
    # V2 stores these settings together; V1 still accepts its original flat file.
    if isinstance(data, dict) and isinstance(data.get("models"), dict):
        data.setdefault("ai_system_prompt", data["models"].get("system_prompt"))
        data.setdefault("ai_fallback_enabled", data["models"].get("enabled"))
    checks = {
        "debounce_seconds": lambda v: type(v) in (float, int) and 0 < v <= 3600,
        "max_auto_replies_per_session": lambda v: type(v) is int and v > 0,
        "ai_system_prompt": lambda v: isinstance(v, str) and bool(v.strip()),
    }
    for key in ("enable_sound_alert", "enable_topmost_popup", "ai_fallback_enabled"):
        checks[key] = lambda v: type(v) is bool
    for key, valid in checks.items():
        if not isinstance(data, dict) or not valid(data.get(key)):
            raise ValueError(f"config.json 的 {key} 缺失或格式不正确")
    faq = read_rules(folder / "faq.csv", "关键词(竖线分隔),匹配模式,标准回复,优先级", faq_row)
    risks = read_rules(folder / "handoff_keywords.csv", "高风险词(竖线分隔),风险分类,弹窗提示原因,暂停该会话自动回复", risk_row)
    return Settings(**{key: data[key] for key in checks}, faq=faq, risks=risks)
