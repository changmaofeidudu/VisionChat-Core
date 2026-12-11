from __future__ import annotations
import csv, json, os, re, sys
import unicodedata
from codecs import BOM_UTF8
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from io import StringIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

FAQ_COLUMNS = ("关键词(竖线分隔)", "匹配模式", "标准回复", "优先级")
HANDOFF_COLUMNS = ("高风险词(竖线分隔)", "风险分类", "弹窗提示原因", "暂停该会话自动回复")
AI_FORBIDDEN_PROMISES = ("免单", "白送", "给你改价", "给你打折", "包赔", "全额退款", "退你差价", "肯定有货", "保证明天到")
DEFAULT_HANDOFF_SOOTHING_REPLY = "已记录您的问题，请等待人工确认。"
AI_UNVERIFIED_PAYMENT = re.compile(
    r"(?:款项|转账|红包)(?:已经?|已确认|确认|确实)?到账"
    r"|(?:已(?:经)?(?:确认)?|确认)(?:到账|收到(?:款项|转账|红包))"
)
_SOOTHING_UNSAFE = re.compile(
    r"\[(?:NEED_HUMAN|IGNORE)\]|[¥￥]|[0-9零一二两三四五六七八九十百千万]+(?:元|块|折|%)"
    r"|(?:给|帮|替|为)(?:您|你)(?:直接|办理|安排|处理)?(?:退款|退钱|赔付|赔偿|改价|降价|打折)"
    r"|(?:这就|马上|我来|同意|答应|保证|确认|已(?:经)?(?:确认|安排|办理)?)(?:退款|退钱|赔付|赔偿|改价|打折)"
    r"|(?:今天|明天|当天|次日).{0,4}(?:发货|发出|送到|到货)",
    re.IGNORECASE,
)


def clean_handoff_soothing_reply(value: object) -> str:
    if not isinstance(value, str):
        return ""
    reply = " ".join(value.split()).strip("\"'“” ")
    compact = unicodedata.normalize("NFKC", reply).replace(" ", "")
    if not any(char.isalnum() for char in compact):
        return ""
    if any(word in compact for word in AI_FORBIDDEN_PROMISES):
        return ""
    if _SOOTHING_UNSAFE.search(compact) or AI_UNVERIFIED_PAYMENT.search(compact):
        return ""
    return reply

_DEVELOPMENT_BASE: Path | None = None


def configure_development_base(path: Path | None) -> None:
    global _DEVELOPMENT_BASE
    _DEVELOPMENT_BASE = Path(path).resolve() if path is not None else None


def get_base_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return _DEVELOPMENT_BASE or Path(__file__).resolve().parents[2]


def resource_path(directory: str, name: str) -> Path:
    if getattr(sys, "frozen", False):
        base = get_base_dir()
        bundled = Path(getattr(sys, "_MEIPASS", base)) / directory / name
        return bundled if bundled.is_file() else base / directory / name
    source = Path(__file__).resolve().parents[1]
    return (source if directory == "defaults" else source.parent) / directory / name

def read_text_auto(path: Path, *, strict: bool = False, keep_newlines: bool = False) -> str:
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return ""
    encodings = ("utf-8-sig",) if data.startswith(BOM_UTF8) else ("utf-8", "gb18030", "gbk")
    for encoding in encodings:
        try:
            content = data.decode(encoding)
            break
        except UnicodeDecodeError:
            if strict and encoding == encodings[-1]:
                raise
    else:
        content = data.decode("utf-8-sig", errors="ignore")
    return content if keep_newlines else content.replace("\r\n", "\n").replace("\r", "\n")


def _write_utf8_bom(path: Path, text: str) -> None:
    _write_bytes_atomic(path, text.encode("utf-8-sig"))


def _write_bytes_atomic(path: Path, data: bytes) -> None:
    stream = NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def ensure_utf8_bom(path: Path) -> None:
    with path.open("rb") as stream:
        if stream.read(len(BOM_UTF8)) == BOM_UTF8:
            return
    _write_utf8_bom(path, read_text_auto(path, strict=True, keep_newlines=True))


def _read_csv_rows(path: Path, *, strict: bool = False) -> list[list[str]]:
    text = read_text_auto(path, strict=strict, keep_newlines=True)
    with StringIO(text, newline="") as stream:
        return list(csv.reader(stream, strict=strict))

def parse_contact_list(raw: str | list[str] | None) -> list[str]:
    if raw is None:
        return []
    items = raw if isinstance(raw, list) else re.split(r"[|,，;\n\r]+", str(raw))
    out, seen = [], set()
    for it in items:
        name = str(it).strip()
        if name and name not in seen:
            out.append(name)
            seen.add(name)
    return out

@dataclass
class FaqRule:
    keywords: list[str]
    match_mode: str
    reply: str
    priority: int = 99

@dataclass
class HandoffRule:
    keywords: list[str]
    category: str
    reason: str
    pause_session: bool = True

@dataclass
class NightModeConfig:
    enabled: bool = False
    start_time: str = "22:00"
    end_time: str = "09:00"
    soothing_reply: str = "已登记您的问题，请等待人工跟进。"
    todo_csv_path: str = "next_day_todo.csv"

DEFAULT_SYSTEM_PROMPT = (
    "你是桌面会话助手。依据给定规则简明回答，不编造商品、金额、库存或时效。"
    "碰到需要人工确认的情况输出 [NEED_HUMAN]。遇到骚扰或广告输出 [IGNORE]。"
)


@dataclass
class ModelConfig:
    enabled: bool = False
    base_url: str = "https://llm.example.invalid/v1"
    model: str = "text-model"
    thinking_mode: bool = False
    send_thinking_option: bool = False
    api_key: str = ""
    vision_enabled: bool = False
    vision_model: str = "vision-model"
    vision_base_url: str = ""
    vision_api_key: str = ""
    media_fallback_reply: str = ""
    timeout_seconds: int = 15
    max_tokens: int = 120
    temperature: float = 0.3
    shop_rules_path: str = "config/shop_rules.txt"
    strict_promise_guard: bool = True
    system_prompt: str = DEFAULT_SYSTEM_PROMPT

@dataclass
class AppConfig:
    ocr_engine: str = "rapidocr"
    reception_mode: str = "whitelist"
    whitelist_contacts: list[str] = field(default_factory=list)
    blocked_contacts: list[str] = field(default_factory=list)
    debounce_seconds: int = 6
    max_auto_replies_per_session: int = 3
    human_delay_seconds_range: list[int] = field(default_factory=lambda: [4, 12])
    max_replies_per_hour: int = 40
    max_replies_per_day: int = 300
    max_consecutive_failures: int = 5
    enable_sound_alert: bool = True
    enable_topmost_popup: bool = True
    compatibility_paste: bool = False
    night_mode: NightModeConfig = field(default_factory=NightModeConfig)
    models: ModelConfig = field(default_factory=ModelConfig)
    continue_after_handoff: bool = False
    handoff_soothing_reply: str = DEFAULT_HANDOFF_SOOTHING_REPLY
    yield_to_user: bool = True
    auto_clear_draft: bool = False

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["continue_after_handoff"] = self.continue_after_handoff is True
        data["auto_clear_draft"] = self.auto_clear_draft is True
        data["handoff_soothing_reply"] = (
            clean_handoff_soothing_reply(self.handoff_soothing_reply) or DEFAULT_HANDOFF_SOOTHING_REPLY
        )
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AppConfig:
        d = cls()
        nr = data.get("night_mode")
        dr = data.get("models")
        nr = nr if isinstance(nr, dict) else {}
        dr = dr if isinstance(dr, dict) else {}
        night = NightModeConfig(
            enabled=bool(nr.get("enabled", d.night_mode.enabled)),
            start_time=str(nr.get("start_time", d.night_mode.start_time)).strip(),
            end_time=str(nr.get("end_time", d.night_mode.end_time)).strip(),
            soothing_reply=str(nr.get("soothing_reply", d.night_mode.soothing_reply)).strip(),
            todo_csv_path=str(nr.get("todo_csv_path", d.night_mode.todo_csv_path)).strip(),
        )
        ds = ModelConfig(
            enabled=bool(dr.get("enabled", d.models.enabled)),
            base_url=str(dr.get("base_url", d.models.base_url)).strip(),
            model=str(dr.get("model", d.models.model)).strip() or "text-model",
            thinking_mode=dr.get("thinking_mode") is True,
            send_thinking_option=dr.get("send_thinking_option") is True,
            api_key=str(dr.get("api_key") or "").strip(),
            vision_enabled=bool(dr.get("vision_enabled", d.models.vision_enabled)),
            vision_model=str(dr.get("vision_model", d.models.vision_model)).strip() or "vision-model",
            vision_base_url=str(dr.get("vision_base_url", d.models.vision_base_url)).strip(),
            vision_api_key=str(dr.get("vision_api_key") or "").strip(),
            media_fallback_reply=str(dr.get("media_fallback_reply", d.models.media_fallback_reply)).strip(),
            timeout_seconds=max(5, int(dr.get("timeout_seconds", d.models.timeout_seconds))),
            max_tokens=max(30, int(dr.get("max_tokens", d.models.max_tokens))),
            temperature=float(dr.get("temperature", d.models.temperature)),
            shop_rules_path=str(dr.get("shop_rules_path", d.models.shop_rules_path)).strip(),
            strict_promise_guard=bool(dr.get("strict_promise_guard", d.models.strict_promise_guard)),
            system_prompt=str(dr.get("system_prompt", d.models.system_prompt)).strip(),
        )
        dl = data.get("human_delay_seconds_range", d.human_delay_seconds_range)
        if not isinstance(dl, list) or len(dl) != 2:
            delay_range = [4, 12]
        else:
            lo, hi = max(0, int(dl[0])), max(0, int(dl[1]))
            delay_range = [min(lo, hi), max(lo, hi)]
        mode = str(data.get("reception_mode", d.reception_mode)).strip().lower()
        if mode not in ("whitelist", "all"):
            mode = "whitelist"
        return cls(
            ocr_engine=str(data.get("ocr_engine", d.ocr_engine)).strip(),
            reception_mode=mode,
            whitelist_contacts=parse_contact_list(data.get("whitelist_contacts")),
            blocked_contacts=parse_contact_list(data.get("blocked_contacts", d.blocked_contacts)),
            debounce_seconds=max(1, int(data.get("debounce_seconds", d.debounce_seconds))),
            max_auto_replies_per_session=max(1, int(data.get("max_auto_replies_per_session", d.max_auto_replies_per_session))),
            human_delay_seconds_range=delay_range,
            max_replies_per_hour=max(1, int(data.get("max_replies_per_hour", d.max_replies_per_hour))),
            max_replies_per_day=max(1, int(data.get("max_replies_per_day", d.max_replies_per_day))),
            max_consecutive_failures=max(1, int(data.get("max_consecutive_failures", d.max_consecutive_failures))),
            enable_sound_alert=bool(data.get("enable_sound_alert", d.enable_sound_alert)),
            enable_topmost_popup=bool(data.get("enable_topmost_popup", d.enable_topmost_popup)),
            compatibility_paste=data.get("compatibility_paste") is True,
            yield_to_user=data.get("yield_to_user", d.yield_to_user) is True,
            auto_clear_draft=data.get("auto_clear_draft") is True,
            night_mode=night,
            models=ds,
            continue_after_handoff=data.get("continue_after_handoff") is True,
            handoff_soothing_reply=(
                clean_handoff_soothing_reply(data.get("handoff_soothing_reply")) or d.handoff_soothing_reply
            ),
        )

class ConfigManager:
    def __init__(self, base_dir: Path | None = None) -> None:
        self.base_dir = Path(base_dir) if base_dir else get_base_dir()
        self.config_dir = self.base_dir / "config"
        self.config_dir.mkdir(parents=True, exist_ok=True)
        self.config_path = self.config_dir / "config.json"
        self.faq_path = self.config_dir / "faq.csv"
        self.handoff_path = self.config_dir / "handoff_keywords.csv"
        self.shop_rules_path = self.config_dir / "shop_rules.txt"

    def resolve_path(self, rel_or_abs: str) -> Path:
        if rel_or_abs == "next_day_todo.csv":
            return self.base_dir / "runtime-data" / rel_or_abs
        p = Path(rel_or_abs)
        return p if p.is_absolute() else (self.base_dir / p)

    def load_config(self) -> AppConfig:
        if not self.config_path.exists():
            cfg = AppConfig()
            self.save_config(cfg)
            return cfg
        try:
            raw = json.loads(read_text_auto(self.config_path) or "{}")
            if not isinstance(raw, dict):
                raw = {}
        except Exception:
            raw = {}
        return AppConfig.from_dict(raw)

    def save_config(self, cfg: AppConfig) -> None:
        self.config_dir.mkdir(parents=True, exist_ok=True)
        data = json.dumps(cfg.to_dict(), ensure_ascii=False, indent=2) + "\n"
        _write_bytes_atomic(self.config_path, data.encode("utf-8"))

    def load_faq_rules(self) -> list[FaqRule]:
        rows = _read_csv_rows(self.faq_path)
        rules = []
        for row in rows[1:]:
            if len(row) < 3:
                continue
            kws = [k.strip() for k in row[0].split("|") if k.strip()]
            reply = row[2].strip()
            if not kws or not reply:
                continue
            try:
                prio = int(str(row[3]).strip()) if len(row) > 3 else 99
            except ValueError:
                prio = 99
            rules.append(FaqRule(kws, row[1].strip() or "包含", reply, prio))
        rules.sort(key=lambda r: r.priority)
        return rules

    def load_handoff_rules(self) -> list[HandoffRule]:
        rows = _read_csv_rows(self.handoff_path)
        rules = []
        for row in rows[1:]:
            if len(row) < 3:
                continue
            kws = [k.strip() for k in row[0].split("|") if k.strip()]
            if not kws:
                continue
            pause = (str(row[3]).strip().lower() not in ("否","false","0","no")) if len(row) > 3 else True
            rules.append(HandoffRule(kws, row[1].strip() or "高风险", row[2].strip() or "命中转人工规则", pause))
        return rules

    def load_rule_rows(self, path: Path) -> list[tuple[str, ...]]:
        try:
            rows = _read_csv_rows(path, strict=True)
        except csv.Error as exc:
            raise ValueError(f"{path.name} 的 CSV 格式有误：{exc}") from exc
        if rows and len(rows[0]) not in (3, 4):
            raise ValueError(f"{path.name} 的表头列数有误")
        result = []
        for number, row in enumerate(rows[1:], start=2):
            if not row:
                continue
            if len(row) not in (3, 4):
                raise ValueError(f"{path.name} 第 {number} 条记录的列数有误")
            result.append(tuple(row) if len(row) == 4 else (*row, ""))
        return result

    @staticmethod
    def _save_rule_rows(path: Path, columns: Sequence[str], rows: Iterable[Sequence[str]]) -> None:
        with StringIO(newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(columns)
            for number, row in enumerate(rows, start=2):
                if len(row) != len(columns):
                    raise ValueError(f"{path.name} 第 {number} 条记录必须有四列")
                writer.writerow(row)
            _write_utf8_bom(path, stream.getvalue())

    def save_faq_rows(self, rows: Iterable[Sequence[str]]) -> None:
        self._save_rule_rows(self.faq_path, FAQ_COLUMNS, rows)

    def save_handoff_rows(self, rows: Iterable[Sequence[str]]) -> None:
        self._save_rule_rows(self.handoff_path, HANDOFF_COLUMNS, rows)

    def get_shop_rules_path(self, cfg: AppConfig | None = None) -> Path:
        if cfg and cfg.models.shop_rules_path:
            return self.resolve_path(cfg.models.shop_rules_path)
        return self.shop_rules_path

    def load_shop_rules(self, cfg: AppConfig | None = None) -> str:
        return read_text_auto(self.get_shop_rules_path(cfg), strict=True).strip()

    def save_shop_rules(self, content: str, cfg: AppConfig | None = None) -> None:
        target = self.get_shop_rules_path(cfg)
        target.parent.mkdir(parents=True, exist_ok=True)
        _write_utf8_bom(target, content)
