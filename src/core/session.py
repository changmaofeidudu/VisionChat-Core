from __future__ import annotations
import re
import time
from dataclasses import dataclass, replace
from datetime import datetime
from functools import partial
from core.config import (
    DEFAULT_HANDOFF_SOOTHING_REPLY, AppConfig, ConfigManager, FaqRule, HandoffRule,
    NightModeConfig, clean_handoff_soothing_reply,
)
from core.llm import ModelClient, LLMResult, reply_engine_status
from core.operations import match_local_shop_rules, parse_local_shop_rules
from core.store import PURE_MEDIA_TEXT, StateStore

SOFT_HANDOFF_CATEGORIES = {"议价/改价", "定制/复杂需求"}
CLOUD_RETRY_SECONDS = 30
HARD_HANDOFF_WORDS = ("售后", "赔偿", "赔付", "理赔", "退款", "退货", "投诉", "转人工")
SOFT_HANDOFF_WORDS = ("改价", "定制")
HARD_HANDOFF_REQUESTS = ("找人工", "要人工", "找真人", "要真人", "别用机器人", "人工客服", "退钱", "钱退给我")
_INFORMATIONAL_RISK_MENTIONS = re.compile(
    r"(?<!不是)(?:不(?:想|需要|用|要求|打算)?|无需)(?:申请)?(?:退款|退货|退换货|退钱|赔付|赔偿|投诉|转人工|找人工|找真人)"
    r"(?!不行|不可以|就|我就)"
    r"|(?:你|您)们?是(?:不是)?真人(?:吗|么)"
    r"|(?:售后|人工客服)(?:服务)?(?:时间|几点|什么时候)"
    r"|(?:退款|退货|换货)(?:政策|规则|流程|条件|说明)"
    r"|垃圾分类"
)

@dataclass
class DecisionResult:
    action: str
    reply_text: str = ""
    reason: str = ""
    source: str = ""
    should_pause: bool = False
    need_popup: bool = False
    night_todo_reason: str = ""

def is_night_time(night_cfg: NightModeConfig, now: datetime | None = None) -> bool:
    if not night_cfg.enabled:
        return False
    cur = now or datetime.now()
    try:
        sh, sm = [int(x) for x in night_cfg.start_time.split(":")]
        eh, em = [int(x) for x in night_cfg.end_time.split(":")]
    except Exception:
        return False
    c, s, e = cur.hour * 60 + cur.minute, sh * 60 + sm, eh * 60 + em
    if s == e:
        return False
    return (s <= c < e) if s < e else (c >= s or c < e)

class ReplyEngine:
    def __init__(self, config_mgr: ConfigManager, store: StateStore) -> None:
        self.config_mgr, self.store = config_mgr, store
        self.cfg, self.faq_rules, self.handoff_rules, self.shop_rules = AppConfig(), [], [], ""
        self.llm: ModelClient | None = None
        self.reload()

    def reload(self) -> None:
        self.cfg = self.config_mgr.load_config()
        self.faq_rules = self.config_mgr.load_faq_rules()
        self.handoff_rules = self.config_mgr.load_handoff_rules()
        try:
            self.shop_rules = self.config_mgr.load_shop_rules(self.cfg)
        except (OSError, ValueError):
            self.shop_rules = ""
        self.local_shop_rules = parse_local_shop_rules(self.shop_rules)
        self._cloud_retry_at = 0.0
        self._cloud_issue = ""
        self._failed_cloud_config = None
        try:
            self.llm = ModelClient(self.cfg.models, self.shop_rules)
        except Exception:
            self.llm = None
            self._cloud_issue = "云端 AI 初始化异常，已启用本地规则"

    @property
    def reply_engine_status(self) -> tuple[str, str]:
        issue = self._cloud_issue if self.llm is None or self._failed_cloud_config == self.cfg.models else ""
        return reply_engine_status(self.cfg.models, issue)

    def _cloud_failed(self) -> None:
        self._cloud_issue = "云端 AI 暂不可用，正在使用本地规则"
        self._cloud_retry_at = time.monotonic() + CLOUD_RETRY_SECONDS
        self._failed_cloud_config = replace(self.cfg.models)

    def _can_ask_cloud(self) -> bool:
        return self.llm is not None and (self._failed_cloud_config != self.cfg.models
                                         or time.monotonic() >= self._cloud_retry_at)

    def _cloud_succeeded(self) -> None:
        self._cloud_issue = ""
        self._cloud_retry_at = 0.0
        self._failed_cloud_config = None

    def _ask_cloud(self, text, *, contact, history, image_b64=None) -> LLMResult:
        try:
            if image_b64:
                result = self.llm.generate_reply(text, contact=contact, history=history, image_b64=image_b64)
            else:
                result = self.llm.generate_reply(text, contact=contact, history=history)
            if not isinstance(result, LLMResult):
                raise ValueError("云端 AI 返回格式异常")
        except Exception:
            result = LLMResult("handoff", unavailable=True)
        if result.unavailable:
            self._cloud_failed()
        else:
            self._cloud_succeeded()
        return result

    def _local_decision(self, text, handoff, *, media=False):
        reply = match_local_shop_rules(text, self.local_shop_rules)
        if reply:
            return DecisionResult("reply", reply, "本地规则模式 · 命中店铺规则", "local_rules")
        if media and self.cfg.models.media_fallback_reply.strip():
            return DecisionResult("reply", self.cfg.models.media_fallback_reply.strip(),
                                  "非文字消息礼貌引导", "media_fallback")
        return handoff("本地规则模式 · 未匹配到店铺话术，转人工核实")

    def _match_handoff(self, text: str) -> HandoffRule | None:
        low = text.lower()
        soft = None
        for r in self.handoff_rules:
            if any(k.lower() in low for k in r.keywords):
                if self.cfg.continue_after_handoff and r.category in SOFT_HANDOFF_CATEGORIES:
                    if soft is None:
                        soft = r
                    continue
                return r
        return soft

    def _match_faq(self, text: str) -> FaqRule | None:
        cleaned = text.strip()
        answers = []
        for rule in self.faq_rules:
            if rule.match_mode == "正则":
                for pattern in rule.keywords:
                    try:
                        if re.fullmatch(pattern, cleaned, flags=re.IGNORECASE):
                            answers.append(rule)
                            break
                    except re.error:
                        continue
                continue
            if rule.match_mode == "精确":
                if any(cleaned.casefold() == key.casefold() for key in rule.keywords):
                    answers.append(rule)
                continue
            # Every non-courtesy word must belong to the same approved answer.
            body = re.sub(r"[\W_]+", "", cleaned.casefold())
            keywords = sorted({key.casefold() for key in rule.keywords if key}, key=len, reverse=True)
            if not keywords:
                continue
            remaining, hits = re.subn("|".join(map(re.escape, keywords)), "", body)
            remaining = re.sub(r"您好|你好|请问一下|请问|你们|什么时候|哪家|多少|可以|是否|支持|谢谢|吗|呢|呀|啊|能|的", "", remaining)
            if hits and not remaining:
                answers.append(rule)
        if answers and len({rule.reply for rule in answers}) == 1:
            return answers[0]
        return None

    def _build_handoff(self, contact: str, text: str, reason: str, platform: str, pause: bool = True,
                       allow_send: bool = True, preview: bool = False, defer_night_todo: bool = False,
                       hard_redline: bool = False, history: list[dict[str, str]] | None = None,
                       image_b64: str | None = None) -> DecisionResult:
        continuing = self.cfg.continue_after_handoff and allow_send
        if continuing:
            pause = False
        if is_night_time(self.cfg.night_mode):
            if not allow_send:
                result = DecisionResult("handoff", "", reason, "night_mode", pause, False, reason)
            else:
                result = DecisionResult("night_handoff", self.cfg.night_mode.soothing_reply,
                                        f"夜间托管转待办：{reason}", "night_mode", pause, False, reason)
            if not preview and not defer_night_todo:
                self.record_night_todo(contact, text, result, platform)
            return result
        if continuing:
            reply = ""
            if self._can_ask_cloud():
                try:
                    reply = self.llm.generate_handoff_soothing_reply(
                        text if text != PURE_MEDIA_TEXT else "", history=history, reason=reason, image_b64=image_b64,
                    )
                    if self.llm.soothing_cloud_failed:
                        self._cloud_failed()
                    elif reply:
                        self._cloud_succeeded()
                except Exception:
                    self._cloud_failed()
            fallback = clean_handoff_soothing_reply(self.cfg.handoff_soothing_reply) or DEFAULT_HANDOFF_SOOTHING_REPLY
            return DecisionResult("reply", reply or fallback, reason, "handoff_soothing", need_popup=hard_redline)
        return DecisionResult("handoff", "", reason, "risk_valve", pause, True)

    def record_night_todo(self, contact: str, text: str, decision: DecisionResult, platform: str = "im") -> None:
        if decision.night_todo_reason:
            path = self.config_mgr.resolve_path(self.cfg.night_mode.todo_csv_path)
            self.store.append_night_todo(path, platform, contact, text, decision.night_todo_reason)

    def decide(self, contact: str, customer_text: str, platform: str = "im", preview: bool = False,
               history: list[dict[str, str]] | None = None, image_b64: str | None = None, *,
               defer_night_todo: bool = False, dedup_key: str | None = None) -> DecisionResult:
        text = (customer_text or "").strip()
        if not text and not image_b64:
            return DecisionResult("ignore", reason="空消息", source="dedup")
        dedup_text = text or PURE_MEDIA_TEXT
        handoff = partial(self._build_handoff, contact, dedup_text, platform=platform, preview=preview,
                          defer_night_todo=defer_night_todo, history=history, image_b64=image_b64)
        if self.store.is_paused(contact):
            return DecisionResult("ignore", reason="该客户已暂停自动回复，等待人工接管", source="paused")
        if self.store.is_duplicate_message(contact, dedup_text, dedup_key=dedup_key):
            return DecisionResult("ignore", reason="已处理过的重复消息", source="dedup")
        if self.store.get_session_state(contact)["auto_reply_count"] >= self.cfg.max_auto_replies_per_session:
            return handoff(f"该客户连续自动回复已达 {self.cfg.max_auto_replies_per_session} 次，转人工跟进", allow_send=False)
        if self.store.get_hourly_reply_count() >= self.cfg.max_replies_per_hour:
            return handoff(f"已达每小时自动回复上限（{self.cfg.max_replies_per_hour}条）", pause=False, allow_send=False)
        if self.store.get_daily_reply_count() >= self.cfg.max_replies_per_day:
            return handoff(f"已达每日自动回复上限（{self.cfg.max_replies_per_day}条）", pause=False, allow_send=False)
        soft_risk = False
        if text:
            # Remove only neutral mentions for risk matching. The model and FAQ still receive the original.
            risk_text = _INFORMATIONAL_RISK_MENTIONS.sub(" ", text) if self.cfg.continue_after_handoff else text
            risk = self._match_handoff(risk_text)
            soft_risk = self.cfg.continue_after_handoff and bool(risk and risk.category in SOFT_HANDOFF_CATEGORIES)
            if risk and not soft_risk:
                return handoff(f"[{risk.category}] {risk.reason}", pause=risk.pause_session, hard_redline=True)
            words = HARD_HANDOFF_WORDS
            if self.cfg.continue_after_handoff:
                words += HARD_HANDOFF_REQUESTS
                soft_risk = soft_risk or any(word in risk_text for word in SOFT_HANDOFF_WORDS)
            else:
                words += SOFT_HANDOFF_WORDS
            if any(word in risk_text for word in words):
                return handoff("交易风险或需要人工确认", hard_redline=True)
            if not image_b64 and not soft_risk:
                faq = self._match_faq(text)
                if faq:
                    return DecisionResult("reply", faq.reply, "命中本地 FAQ 话术库", "faq")
        if image_b64:
            has_vision = bool(
                self._can_ask_cloud()
                and self.cfg.models.enabled
                and self.cfg.models.vision_enabled
                and (self.cfg.models.vision_api_key or self.cfg.models.api_key).strip()
            )
            if has_vision:
                res = self._ask_cloud(text, contact=contact, history=history, image_b64=image_b64)
                if res.unavailable:
                    return self._local_decision(text, handoff, media=True)
                if res.action == "ignore":
                    return DecisionResult("ignore", reason=res.reason, source=res.source or "vision")
                if res.action == "reply" and res.reply_text:
                    return DecisionResult("reply", res.reply_text, res.reason, res.source or "vision")
                # A vision-only escalation can flag a red line that local text routing cannot see.
                visual_redline = (
                    self.cfg.continue_after_handoff and not soft_risk and res.raw_text.strip().upper() == "[NEED_HUMAN]"
                    and not any(word in text for word in ("转账", "红包", "转你了", "我转了", "给你转了"))
                )
                return handoff(res.reason or "AI 建议转人工", hard_redline=visual_redline)
            return self._local_decision(text, handoff, media=True)
        if self._can_ask_cloud() and self.cfg.models.enabled and self.cfg.models.api_key.strip():
            res = self._ask_cloud(text, contact=contact, history=history)
            if res.unavailable:
                return self._local_decision(text, handoff)
            if res.action == "ignore":
                return DecisionResult("ignore", reason=res.reason, source="models")
            if res.action == "reply" and res.reply_text:
                return DecisionResult("reply", res.reply_text, res.reason, "models")
            return handoff(res.reason or "AI 建议转人工")
        return self._local_decision(text, handoff)

    def commit_decision(self, contact: str, customer_text: str, decision: DecisionResult, platform: str = "im", *,
                        dedup_key: str | None = None) -> None:
        self.store.finish_decision(platform, contact, customer_text, decision, dedup_key=dedup_key)
