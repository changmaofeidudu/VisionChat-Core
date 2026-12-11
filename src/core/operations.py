import os
import tempfile
from datetime import date, datetime, timedelta
from pathlib import Path

from core.config import AI_FORBIDDEN_PROMISES, AI_UNVERIFIED_PAYMENT, resource_path
from core.llm import redact


SHOP_RULE_FIELDS = {
    "人工在线时间": ("人工在线", "营业时间", "几点上班"),
    "发货时效": ("什么时候发货", "多久发货", "发货时效"),
    "默认快递": ("什么快递", "哪家快递", "默认快递"),
    "包邮与特殊地区运费": ("包邮", "邮费", "运费"),
    "发票说明": ("发票", "开票"),
}


def parse_local_shop_rules(content: str) -> list[tuple[tuple[str, ...], str]]:
    rules = []
    for line in content.splitlines():
        line = line.strip().lstrip("- ").strip()
        if "=>" in line:
            keys, _, reply = line.partition("=>")
            keywords = tuple(keyword.strip().casefold() for keyword in keys.split("|") if keyword.strip())
        else:
            field, _, reply = line.replace("：", ":", 1).partition(":")
            keywords = SHOP_RULE_FIELDS.get(field.strip(), ())
            if keywords:
                reply = f"{field.strip()}：{reply.strip()}" if reply.strip() else ""
        reply = reply.strip()
        compact = "".join(reply.split())
        if (keywords and reply and "待填写" not in reply and not any(word in compact for word in AI_FORBIDDEN_PROMISES)
                and not AI_UNVERIFIED_PAYMENT.search(compact)
                and "[NEED_HUMAN]" not in reply.upper() and "[IGNORE]" not in reply.upper()):
            rules.append((keywords, reply))
    return rules


def match_local_shop_rules(text: str, rules: list[tuple[tuple[str, ...], str]]) -> str:
    message = text.casefold()
    answers = {answer for keywords, answer in rules if any(keyword in message for keyword in keywords)}
    return answers.pop() if len(answers) == 1 else ""


def append_runtime_log(data_dir: Path, speaker: str, content: str, tag: str,
                       *, now: datetime | None = None) -> None:
    now = now if now is not None else datetime.now()
    today = now.date()
    cutoff = today - timedelta(days=14)
    prefix = "运行日志_"
    log_path = data_dir / f"{prefix}{today.isoformat()}.log"
    tag, speaker, content = (" ".join(redact(value).splitlines()) for value in (tag, speaker, content))
    line = f"{now:%Y-%m-%d %H:%M:%S}  [{tag}]  {speaker}  {content}\n"
    try:
        data_dir.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8", errors="replace", newline="\n") as stream:
            stream.write(line)
        for path in data_dir.glob(f"{prefix}*.log"):
            label = path.stem.removeprefix(prefix)
            try:
                day = date.fromisoformat(label)
                if day.isoformat() == label and day < cutoff:
                    path.unlink(missing_ok=True)
            except (OSError, ValueError):
                continue
    except OSError:
        pass


def prepare_data(base: Path) -> Path:
    config_dir = base / "config"
    config_dir.mkdir(parents=True, exist_ok=True)
    data = base / "runtime-data"
    data.mkdir(exist_ok=True)
    for example, name in (
        ("config.example.json", "config.json"),
        ("faq.example.csv", "faq.csv"),
        ("handoff_keywords.example.csv", "handoff_keywords.csv"),
    ):
        target = config_dir / name
        if target.exists():
            continue
        content = resource_path("", example).read_bytes()
        stream = tempfile.NamedTemporaryFile(dir=config_dir, prefix=".defaults-", suffix=".tmp", delete=False)
        stage = Path(stream.name)
        try:
            with stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            try:
                os.link(stage, target)
            except FileExistsError:
                pass
            except OSError:
                # Exclusive creation keeps an existing user file intact.
                try:
                    with target.open("xb") as destination:
                        destination.write(content)
                except FileExistsError:
                    pass
        finally:
            stage.unlink(missing_ok=True)
    return data
