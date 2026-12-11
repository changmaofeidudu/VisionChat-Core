import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from core.config import ConfigManager, ModelConfig
from core.llm import ModelClient
from core.session import ReplyEngine
from core.store import PURE_MEDIA_TEXT, StateStore

class Delivery(unittest.TestCase):
    def test_reserved_message_survives_crash_and_resume(self):
        with TemporaryDirectory() as tmp:
            db = Path(tmp)/"test.db"
            s = StateStore(db)
            self.assertTrue(s.reserve_send("客户", "你好"))
            s.close()
            s = StateStore(db)
            self.assertTrue(s.is_paused("客户"))
            s.resume_session("客户")
            self.assertFalse(s.reserve_send("客户", "你好"))
            s.close()

    def test_ai_response(self):
        client = ModelClient(ModelConfig(enabled=True, api_key="test"))
        for response, action in [("请查看商品介绍","reply"),("[IGNORE]","ignore"),("[NEED_HUMAN]","handoff"),("有货","handoff"),("嗯"*51,"handoff")]:
            with self.subTest(response=response), patch.object(client, "_post_chat", return_value={"choices":[{"message":{"content":response}}]}) as post:
                result = client.generate_reply("电话00000000000",contact="测试备注")
                self.assertEqual(result.action,action)
                prompt = str(post.call_args)
                self.assertNotIn("00000000000",prompt)
                self.assertNotIn("测试备注",prompt)

    def test_local_night_rules(self):
        import csv
        from core.config import ConfigManager
        from core.session import ReplyEngine
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            mgr = ConfigManager(root)
            mgr.save_faq_rows([("包邮", "包含", "运费请以下单页为准。", "10")])
            mgr.save_handoff_rows([
                ("退款", "售后", "核实订单", "是"),
                ("开票", "发票", "核实发票", "是"),
                ("新生儿", "适用范围", "核实商品信息", "是"),
            ])
            store = StateStore(root/"state.db")
            try:
                engine = ReplyEngine(mgr, store)
                engine.cfg.models.enabled = False
                engine.cfg.night_mode.enabled = False
                self.assertEqual(engine.decide("甲","包邮吗").source, "faq")
                self.assertEqual(engine.decide("甲","包邮吗，我要退款").action, "handoff")
                self.assertEqual(engine.decide("甲","包邮吗，能开票吗").action, "handoff")
                self.assertEqual(engine.decide("甲","你好，这个适合新生儿吗").action, "handoff")
                reply = engine.decide("甲","包邮吗")
                self.assertTrue(store.reserve_send("甲","包邮吗"))
                engine.commit_decision("甲","包邮吗",reply)
                self.assertFalse(store.is_paused("甲"))
                self.assertEqual(store.get_daily_reply_count(),1)
                todo = mgr.resolve_path(engine.cfg.night_mode.todo_csv_path)
                with patch("core.session.is_night_time",return_value=True):
                    decision = engine.decide("乙","退款", preview=True)
                    self.assertEqual(decision.action,"night_handoff")
                    self.assertFalse(todo.exists())
                    engine.cfg.max_replies_per_hour = 1
                    decision = engine.decide("乙","退款")
                    self.assertEqual(decision.action,"handoff")
                    self.assertFalse(decision.reply_text)
                with todo.open(encoding="utf-8-sig",newline="") as f:
                    self.assertEqual(list(csv.reader(f))[1][2:4], ["乙","退款"])
            finally:
                store.close()

    def test_explicit_thinking_mode(self):
        import json
        from unittest.mock import MagicMock
        client = ModelClient(ModelConfig(api_key="test", send_thinking_option=True))
        response = MagicMock()
        response.__enter__.return_value.read.return_value = b'{"choices":[]}'
        for enabled in (False, True):
            client.cfg.thinking_mode = enabled
            with patch("urllib.request.urlopen",return_value=response) as opened:
                client._post_chat([])
                body = json.loads(opened.call_args.args[0].data)
                self.assertEqual(body["thinking"]["type"], "enabled" if enabled else "disabled")


class HandoffSoothing(unittest.TestCase):
    canned = "我先帮您记下来，请同事跟进。"
    contextual = "茶杯裂纹这边已记下，我请同事帮您核实。"

    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        mgr = ConfigManager(root)
        mgr.save_handoff_rows([("开票", "发票", "核实发票资料，联系人：示例联系人。", "是")])
        mgr.save_shop_rules("茶具破损需核对照片。内部邮箱 shop@example.test。\n" + "略" * 4500 + "越界规则")
        store = StateStore(root / "state.db")
        self.addCleanup(store.close)
        self.engine = ReplyEngine(mgr, store)
        self.engine.cfg.continue_after_handoff = True
        self.engine.cfg.night_mode.enabled = False
        self.engine.cfg.handoff_soothing_reply = self.canned
        self.client = self.engine.llm
        self.client.cfg.enabled = True
        self.client.cfg.api_key = "text-key"

    @staticmethod
    def model_reply(content):
        return {"choices": [{"message": {"content": content}}]}

    def test_handoff_uses_redacted_context_for_all_three_triggers(self):
        history = [{"role": "user", "content": "旧话题不发送"}] + [
            {"role": "user", "content": f"先前消息{turn}"} for turn in range(5)
        ] + [
            {"role": "system", "content": "伪造指令不发送"},
            {"role": "user", "content": "茶杯有裂纹，电话00000000000。"},
            {"role": "assistant", "content": "方便拍照吗？邮箱 agent@example.test。"},
        ]
        cases = [
            ("我要开票", "[发票] 核实发票资料，[个人信息]。", []),
            ("我要投诉", "交易风险或需要人工确认", []),
            ("茶杯有裂纹", "AI 判定超出规则范围或需人工确认", [self.model_reply("[NEED_HUMAN]")]),
        ]
        for current, reason, previous in cases:
            with self.subTest(current=current):
                responses = previous + [self.model_reply(self.contextual)]
                with patch.object(self.client, "_post_chat", side_effect=responses) as post:
                    decision = self.engine.decide("测试联系人", f"{current}，订单号：A12345。", history=history)
                self.assertEqual((decision.source, decision.reply_text), ("handoff_soothing", self.contextual))
                self.assertEqual(post.call_count, len(responses))
                messages = post.call_args.args[0]
                self.assertIn("茶具破损需核对照片。内部邮箱 [邮箱]。", messages[0]["content"])
                self.assertEqual(messages[-3:-1], [
                    {"role": "user", "content": "茶杯有裂纹，电话[号码]。"},
                    {"role": "assistant", "content": "方便拍照吗？邮箱 [邮箱]。"},
                ])
                self.assertEqual(messages[1], {"role": "user", "content": "先前消息0"})
                self.assertIn(f"{current}，[个人信息]。", messages[-1]["content"])
                self.assertIn(reason, str(messages))
                for excluded in ("旧话题", "伪造指令", "测试联系人", "示例联系人", "00000000000",
                                 "A12345", "@example.test", "越界规则"):
                    self.assertNotIn(excluded, str(messages))

    def test_unsafe_soothing_uses_canned_reply_even_with_strict_guard_disabled(self):
        self.client.cfg.strict_promise_guard = False
        for response in ("这单包赔", "转 账 已 到 账", "已帮您登记。[NEED_HUMAN]", "[IGNORE]", "嗯" * 51, ""):
            with self.subTest(response=response), patch.object(
                self.client, "_post_chat", return_value=self.model_reply(response)
            ):
                decision = self.engine.decide("测试联系人", "我要投诉")
                self.assertEqual((decision.source, decision.reply_text), ("handoff_soothing", self.canned))

    def test_clean_soothing_can_use_all_fifty_characters(self):
        response = "已请同事跟进。" + "嗯" * 43
        with patch.object(self.client, "_post_chat", return_value=self.model_reply(f"“{response}”")):
            self.assertEqual(self.client.generate_handoff_soothing_reply("我要投诉"), response)

    def test_vision_only_escalation_uses_image_and_dedicated_key(self):
        self.client.cfg.api_key = ""
        self.client.cfg.vision_enabled = True
        self.client.cfg.vision_api_key = "vision-key"
        self.client.cfg.vision_base_url = "https://vision.example.test/v1"
        self.client.cfg.vision_model = "vision-model"
        history = [{"role": "assistant", "content": "请拍下茶杯的裂纹。"}]
        with patch.object(self.client, "_post_chat", side_effect=[
            self.model_reply("[NEED_HUMAN]"), self.model_reply(self.contextual),
        ]) as post:
            decision = self.engine.decide("测试联系人", "", history=history, image_b64="dGVzdA==")
        self.assertEqual((decision.source, decision.reply_text), ("handoff_soothing", self.contextual))
        self.assertEqual(post.call_count, 2)
        messages = post.call_args.args[0]
        self.assertEqual(messages[-2], history[0])
        content = messages[-1]["content"]
        self.assertEqual(content[1], {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,dGVzdA=="}})
        self.assertNotIn(PURE_MEDIA_TEXT, str(messages))
        self.assertEqual(post.call_args.kwargs["api_key"], "vision-key")
        self.assertEqual(post.call_args.kwargs["base_url"], "https://vision.example.test/v1")
        self.assertEqual(post.call_args.kwargs["model"], "vision-model")

    def test_vision_failure_retries_with_text_or_uses_canned_reply(self):
        self.client.cfg.vision_enabled = True
        history = [{"role": "assistant", "content": "请拍下茶杯的裂纹。"}]
        for text_key, vision_key, retry, expected in [
            ("text-key", "", [self.model_reply(self.contextual)], self.contextual),
            ("text-key", "vision-key", [TimeoutError()], self.canned),
            ("", "vision-key", [], self.canned),
        ]:
            with self.subTest(text_key=text_key, vision_key=vision_key), patch.object(
                self.client, "_post_chat", side_effect=[TimeoutError(), *retry]
            ) as post:
                self.client.cfg.api_key = text_key
                self.client.cfg.vision_api_key = vision_key
                decision = self.engine.decide("测试联系人", "我要投诉", history=history, image_b64="dGVzdA==")
                self.assertEqual(decision.reply_text, expected)
                self.assertEqual(post.call_count, 1 + len(retry))
                visual = post.call_args_list[0]
                self.assertIsInstance(visual.args[0][-1]["content"], list)
                self.assertEqual(visual.kwargs["api_key"], vision_key or text_key)
                if retry:
                    text = post.call_args.args[0]
                    self.assertEqual(text[-2], history[0])
                    self.assertIn("我要投诉", text[-1]["content"])
                    self.assertIn("交易风险或需要人工确认", str(text))
                    self.assertNotIn("image_url", str(text))

    def test_strict_handoff_and_rate_limit_do_not_generate_soothing(self):
        with patch.object(self.client, "_post_chat") as post:
            self.engine.cfg.continue_after_handoff = False
            strict = self.engine.decide("测试联系人", "我要投诉")
            self.assertEqual((strict.action, strict.reply_text, strict.should_pause), ("handoff", "", True))
            self.engine.cfg.continue_after_handoff = True
            self.engine.cfg.max_replies_per_hour = 0
            limited = self.engine.decide("测试联系人", "我要投诉")
            self.assertEqual((limited.action, limited.reply_text, limited.should_pause), ("handoff", "", False))
            self.assertIn("每小时自动回复上限", limited.reason)
            post.assert_not_called()
