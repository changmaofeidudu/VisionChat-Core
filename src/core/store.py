from __future__ import annotations
import os, csv, hashlib, json, re, sqlite3, threading, time, unicodedata
from codecs import BOM_UTF8
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from core.config import ensure_utf8_bom

UNKNOWN_CUSTOMER_TEXT = "（尚未安全读到客户原话）"
PURE_MEDIA_TEXT = "[图片/非文字消息]"
REPEAT_MESSAGE_COOLDOWN_SECONDS = 300.0

def normalize_for_hash(text: str) -> str:
    return re.sub(r"[\s\u3000，。！？、：；,.!?:;\"'“”‘’()（）【】\[\]-]+", "", text or "").lower()

def text_fingerprint(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text or "").casefold()
    normalized = re.sub(r"(?<!\d)[.,]|[.,](?!\d)|[!?。]", "", normalized)
    normalized = "".join(normalized.split())
    return "v2:" + hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _message_fingerprint(text: str, dedup_key: str | None) -> str:
    fingerprint = text_fingerprint(text)
    if not dedup_key:
        return fingerprint
    layout_hash = hashlib.sha256(dedup_key.encode("utf-8")).hexdigest()
    if text == PURE_MEDIA_TEXT:
        return "media:v1:" + layout_hash
    return f"batch:v1:{fingerprint[3:]}:{layout_hash}"


def _matches_fingerprint(stored: str, text: str, dedup_key: str | None = None) -> bool:
    if not stored:
        return False
    if text == PURE_MEDIA_TEXT and dedup_key:
        return stored == _message_fingerprint(text, dedup_key)
    if stored.startswith("media:v1:"):
        return text == PURE_MEDIA_TEXT
    if stored.startswith("batch:v1:"):
        if dedup_key:
            return stored == _message_fingerprint(text, dedup_key)
        return stored.startswith(f"batch:v1:{text_fingerprint(text)[3:]}:")
    if stored.startswith("v2:"):
        return stored == text_fingerprint(text)
    return stored == hashlib.sha1(normalize_for_hash(text).encode("utf-8")).hexdigest()


def _is_duplicate(state: sqlite3.Row | None, text: str, dedup_key: str | None) -> bool:
    if not state or not _matches_fingerprint(state["last_msg_hash"], text, dedup_key):
        return False
    replied_at = state["last_reply_ts"]
    if state["paused"] or replied_at <= 0:
        return True
    if dedup_key and text != PURE_MEDIA_TEXT and not state["last_msg_hash"].startswith("batch:v1:"):
        # A visible outgoing anchor can establish a new batch after a completed unkeyed reply.
        return False
    return time.time() - replied_at <= REPEAT_MESSAGE_COOLDOWN_SECONDS

def safe_csv_cell(cell):
    if isinstance(cell, str) and cell.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + cell
    return cell

class StateStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._in_flight: set[str] = set()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_tables()

    def _init_tables(self) -> None:
        with self._lock:
            self._conn.executescript(
                "CREATE TABLE IF NOT EXISTS paused_sessions (contact TEXT PRIMARY KEY, platform TEXT NOT NULL DEFAULT 'im', reason TEXT NOT NULL DEFAULT '', last_customer_msg TEXT NOT NULL DEFAULT '', paused_at TEXT NOT NULL);"
                "CREATE TABLE IF NOT EXISTS human_attention (contact TEXT PRIMARY KEY, platform TEXT NOT NULL, reason TEXT NOT NULL, last_customer_msg TEXT NOT NULL, paused_at TEXT NOT NULL);"
                "CREATE TABLE IF NOT EXISTS session_state (contact TEXT PRIMARY KEY, auto_reply_count INTEGER NOT NULL DEFAULT 0, last_msg_hash TEXT NOT NULL DEFAULT '', last_reply_ts REAL NOT NULL DEFAULT 0);"
                "CREATE TABLE IF NOT EXISTS reply_logs (id INTEGER PRIMARY KEY AUTOINCREMENT, platform TEXT NOT NULL, contact TEXT NOT NULL, customer_msg TEXT NOT NULL, bot_reply TEXT NOT NULL, action TEXT NOT NULL, source TEXT NOT NULL, created_ts REAL NOT NULL, created_at TEXT NOT NULL);"
            )
            with self._conn:
                self._conn.execute("BEGIN IMMEDIATE")
                if self._conn.execute("PRAGMA user_version").fetchone()[0] == 0:
                    self._upgrade_reply_timestamps()
                    self._conn.execute("PRAGMA user_version=1")

    def _upgrade_reply_timestamps(self) -> None:
        # Older builds also stamped handoffs and retained a previous reply's time after reservation.
        # A zero reply count can indicate that the old build already rebuilt the baseline on resume.
        self._conn.execute("UPDATE session_state SET last_reply_ts=0 WHERE auto_reply_count=0 AND last_reply_ts>0")
        pending = {name: (fingerprint, timestamp) for name, fingerprint, timestamp in self._conn.execute(
            "SELECT contact,last_msg_hash,last_reply_ts FROM session_state WHERE last_reply_ts>0"
        )}
        if not pending:
            return
        unconfirmed = set(pending)
        for name, text, action, timestamp in self._conn.execute(
            "SELECT contact,customer_msg,action,created_ts FROM reply_logs ORDER BY id"
        ):
            state = pending.get(name)
            if state is None:
                continue
            fingerprint, state_timestamp = state
            if not 0 <= timestamp - state_timestamp <= 2:
                continue
            del pending[name]
            if (action in ("reply", "night_handoff") and not fingerprint.startswith("media:v1:")
                    and _matches_fingerprint(fingerprint, text)):
                unconfirmed.remove(name)
            if not pending:
                break
        self._conn.executemany(
            "UPDATE session_state SET last_reply_ts=0 WHERE contact=?",
            [(name,) for name in unconfirmed],
        )

    def _dedup_state(self, name: str) -> sqlite3.Row | None:
        return self._conn.execute(
            "SELECT s.last_msg_hash, s.last_reply_ts, p.contact IS NOT NULL AS paused "
            "FROM session_state s LEFT JOIN paused_sessions p ON p.contact=s.contact WHERE s.contact=?",
            (name,),
        ).fetchone()

    def reserve_send(self, contact: str, customer_text: str, platform: str = "im", *,
                     in_flight: bool = False, dedup_key: str | None = None) -> bool:
        """Persist an uncertain delivery before typing. Only human recovery or success clears it."""
        name = contact.strip()
        fp = _message_fingerprint(customer_text, dedup_key)
        with self._lock, self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            if _is_duplicate(self._dedup_state(name), customer_text, dedup_key):
                return False
            reserved = self._conn.execute(
                "INSERT OR IGNORE INTO paused_sessions VALUES (?,?,?,?,?)",
                (name, platform, "发送结果待确认", customer_text, datetime.now().isoformat(timespec="seconds")),
            )
            if not reserved.rowcount:
                return False
            self._conn.execute(
                "INSERT INTO session_state(contact,last_msg_hash) VALUES (?,?) ON CONFLICT(contact) DO UPDATE SET "
                "last_msg_hash=excluded.last_msg_hash,last_reply_ts=0",
                (name, fp),
            )
            self._conn.commit()
            if in_flight:
                self._in_flight.add(name)
            return True

    def release_send(self, contact: str) -> None:
        with self._lock:
            self._in_flight.discard(contact.strip())

    def finish_decision(self, platform, contact, customer_text, decision, *, dedup_key: str | None = None):
        name = contact.strip()
        sent = decision.action in ("reply", "night_handoff")
        handled = sent or decision.action == "handoff" or decision.source in ("models", "vision")
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._lock, self._conn:
            now_ts = time.time()
            if handled:
                self._conn.execute(
                    "INSERT INTO session_state VALUES (?,?,?,?) ON CONFLICT(contact) DO UPDATE SET "
                    "auto_reply_count=auto_reply_count+excluded.auto_reply_count, last_msg_hash=excluded.last_msg_hash,last_reply_ts=excluded.last_reply_ts",
                    (name, int(sent), _message_fingerprint(customer_text, dedup_key), now_ts if sent else 0),
                )
            if decision.should_pause:
                self._conn.execute("INSERT OR REPLACE INTO paused_sessions VALUES (?,?,?,?,?)", (name, platform, decision.reason, customer_text, now))
            elif sent:
                self._conn.execute("DELETE FROM paused_sessions WHERE contact=? AND reason=? AND last_customer_msg=?", (name,"发送结果待确认",customer_text))
            if decision.need_popup and not decision.should_pause:
                self._conn.execute("INSERT OR REPLACE INTO human_attention VALUES (?,?,?,?,?)",
                                   (name, platform, decision.reason, customer_text, now))
            self._conn.execute(
                "INSERT INTO reply_logs(platform,contact,customer_msg,bot_reply,action,source,created_ts,created_at) VALUES (?,?,?,?,?,?,?,?)",
                (platform,name,customer_text,decision.reply_text,decision.action,decision.source,now_ts,now),
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def pause_session(self, contact: str, reason: str, last_customer_msg: str = "", platform: str = "im", *,
                      dedup_key: str | None = None) -> None:
        name = contact.strip()
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO paused_sessions (contact, platform, reason, last_customer_msg, paused_at) VALUES (?,?,?,?,?) "
                "ON CONFLICT(contact) DO UPDATE SET platform=excluded.platform, reason=excluded.reason, last_customer_msg=excluded.last_customer_msg, paused_at=excluded.paused_at",
                (name, platform, reason, last_customer_msg, now_str),
            )
            if last_customer_msg and last_customer_msg != UNKNOWN_CUSTOMER_TEXT and dedup_key:
                self._conn.execute(
                    "INSERT INTO session_state(contact,last_msg_hash) VALUES (?,?) "
                    "ON CONFLICT(contact) DO UPDATE SET last_msg_hash=excluded.last_msg_hash,last_reply_ts=0",
                    (name, _message_fingerprint(last_customer_msg, dedup_key)),
                )

    def resume_session(self, contact: str) -> bool:
        name = contact.strip()
        with self._lock, self._conn:
            if name in self._in_flight:
                return False
            self._conn.execute("BEGIN IMMEDIATE")
            row = self._conn.execute("SELECT contact,last_customer_msg FROM paused_sessions WHERE contact = ?", (name,)).fetchone()
            if not row:
                return self._conn.execute("DELETE FROM human_attention WHERE contact = ?", (name,)).rowcount > 0
            self._reset_baseline(*row)
            return True

    def _reset_baseline(self, name: str, last_customer_msg: str) -> None:
        if last_customer_msg and last_customer_msg != UNKNOWN_CUSTOMER_TEXT:
            fingerprint = text_fingerprint(last_customer_msg)
            self._conn.execute(
                "INSERT INTO session_state(contact,last_msg_hash) VALUES (?,?) ON CONFLICT(contact) DO UPDATE SET "
                "auto_reply_count=0,last_reply_ts=0,last_msg_hash=CASE "
                "WHEN (? AND session_state.last_msg_hash LIKE 'media:v1:%') OR session_state.last_msg_hash LIKE ? "
                "THEN session_state.last_msg_hash ELSE excluded.last_msg_hash END",
                (name, fingerprint, last_customer_msg == PURE_MEDIA_TEXT, f"batch:v1:{fingerprint[3:]}:%"),
            )
        else:
            self._conn.execute("UPDATE session_state SET auto_reply_count = 0 WHERE contact = ?", (name,))
        self._conn.execute("DELETE FROM paused_sessions WHERE contact = ?", (name,))
        self._conn.execute("DELETE FROM human_attention WHERE contact = ?", (name,))

    def resume_all_sessions(self) -> int:
        with self._lock, self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            contacts = [row for row in self._conn.execute("SELECT contact,last_customer_msg FROM paused_sessions")
                        if row[0] not in self._in_flight]
            for row in contacts:
                self._reset_baseline(*row)
            reminders = [row for row in self._conn.execute("SELECT contact FROM human_attention")
                         if row[0] not in self._in_flight]
            self._conn.executemany("DELETE FROM human_attention WHERE contact = ?", reminders)
            return len(contacts) + len(reminders)

    def is_paused(self, contact: str) -> bool:
        with self._lock:
            return self._conn.execute("SELECT 1 FROM paused_sessions WHERE contact = ?", (contact.strip(),)).fetchone() is not None

    def list_paused_sessions(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT contact, platform, reason, last_customer_msg, paused_at FROM paused_sessions ORDER BY paused_at DESC").fetchall()
            return [dict(r) for r in rows]

    def list_attention_sessions(self) -> list[dict[str, Any]]:
        with self._lock:
            fields = "contact, platform, reason, last_customer_msg, paused_at"
            rows = self._conn.execute(
                f"SELECT {fields} FROM paused_sessions UNION ALL SELECT {fields} FROM human_attention "
                "WHERE contact NOT IN (SELECT contact FROM paused_sessions) ORDER BY paused_at DESC, contact"
            ).fetchall()
            return [dict(row) for row in rows]

    def get_session_state(self, contact: str) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute("SELECT auto_reply_count, last_msg_hash, last_reply_ts FROM session_state WHERE contact = ?", (contact.strip(),)).fetchone()
            return dict(row) if row else {"auto_reply_count": 0, "last_msg_hash": "", "last_reply_ts": 0.0}

    def is_duplicate_message(self, contact: str, text: str, *, dedup_key: str | None = None) -> bool:
        with self._lock:
            return _is_duplicate(self._dedup_state(contact.strip()), text, dedup_key)

    def mark_message_handled(self, contact: str, customer_text: str, increment_reply: bool = True) -> None:
        name, fp = contact.strip(), text_fingerprint(customer_text)
        with self._lock:
            row = self._conn.execute("SELECT auto_reply_count FROM session_state WHERE contact = ?", (name,)).fetchone()
            cur = int(row["auto_reply_count"]) if row else 0
            nxt = cur + 1 if increment_reply else cur
            self._conn.execute(
                "INSERT INTO session_state (contact, auto_reply_count, last_msg_hash, last_reply_ts) VALUES (?,?,?,?) "
                "ON CONFLICT(contact) DO UPDATE SET auto_reply_count=excluded.auto_reply_count, last_msg_hash=excluded.last_msg_hash, last_reply_ts=excluded.last_reply_ts",
                (name, nxt, fp, 0),
            )
            self._conn.commit()

    def log_event(self, platform: str, contact: str, customer_msg: str, bot_reply: str, action: str, source: str) -> None:
        now_ts, now_str = time.time(), datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._lock:
            self._conn.execute(
                "INSERT INTO reply_logs (platform, contact, customer_msg, bot_reply, action, source, created_ts, created_at) VALUES (?,?,?,?,?,?,?,?)",
                (platform, contact.strip(), customer_msg, bot_reply, action, source, now_ts, now_str),
            )
            self._conn.commit()

    def export_reply_logs(self, output_path: Path, fmt: str = "csv", limit: int | None = None) -> int:
        """Export newest records first, using the log ID for deterministic order."""
        fmt = fmt.lower()
        if fmt not in ("csv", "jsonl"):
            raise ValueError("导出格式须为 CSV 或 JSONL。")
        if limit is not None and (type(limit) is not int or limit < 0):
            raise ValueError("导出条数须为非负整数。")
        target = Path(output_path)
        db = self.db_path.resolve()
        protected = {db.with_name(db.name + suffix) for suffix in ("", "-wal", "-shm", "-journal")}
        if target.resolve() in protected:
            raise ValueError("请选择不同于会话数据库的导出文件。")
        columns = ("id", "created_at", "created_ts", "platform", "contact",
                   "customer_msg", "bot_reply", "action", "source")
        query = f"SELECT {', '.join(columns)} FROM reply_logs ORDER BY id DESC"
        params = ()
        if limit is not None:
            query += " LIMIT ?"
            params = (limit,)
        with self._lock:
            rows = self._conn.execute(query, params).fetchall()

        temp = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8-sig" if fmt == "csv" else "utf-8",
                                    newline="", dir=target.parent, delete=False) as file:
                temp = Path(file.name)
                if fmt == "csv":
                    writer = csv.writer(file)
                    writer.writerow(columns)
                    writer.writerows([safe_csv_cell(cell) for cell in row] for row in rows)
                else:
                    for row in rows:
                        file.write(json.dumps(dict(row), ensure_ascii=False) + "\n")
            temp.replace(target)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)
        return len(rows)

    def get_hourly_reply_count(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS cnt FROM reply_logs WHERE action IN ('reply','night_handoff') AND created_ts >= ?", (time.time() - 3600,)).fetchone()
            return int(row["cnt"]) if row else 0

    def get_daily_reply_count(self) -> int:
        prefix = datetime.now().strftime("%Y-%m-%d") + "%"
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS cnt FROM reply_logs WHERE action IN ('reply','night_handoff') AND created_at LIKE ?", (prefix,)).fetchone()
            return int(row["cnt"]) if row else 0

    def prepare_night_todo(self, csv_path: Path) -> None:
        self._write_night_todo(csv_path)

    def append_night_todo(self, csv_path: Path, platform: str, contact: str, customer_msg: str, reason: str) -> None:
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cells = [now_str, platform, contact.strip(), customer_msg.strip(), reason, "待人工跟进"]
        self._write_night_todo(csv_path, cells)

    def _write_night_todo(self, csv_path: Path, cells: list[str] | None = None) -> None:
        target = Path(csv_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            need_hdr = (not target.exists()) or target.stat().st_size == 0
            need_linebreak = False
            if not need_hdr:
                ensure_utf8_bom(target)
                with target.open("rb") as existing:
                    need_hdr = existing.seek(0, os.SEEK_END) == len(BOM_UTF8)
                    if cells is not None and not need_hdr:
                        existing.seek(-1, os.SEEK_END)
                        need_linebreak = existing.read(1) not in (b"\r", b"\n")
            if not need_hdr and cells is None:
                return
            with target.open("a", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f)
                if need_hdr:
                    w.writerow(["时间", "平台", "客户名", "客户原话", "触发原因", "处理状态"])
                elif need_linebreak:
                    f.write("\r\n")
                if cells is not None:
                    w.writerow(map(safe_csv_cell, cells))
                f.flush()
                os.fsync(f.fileno())
