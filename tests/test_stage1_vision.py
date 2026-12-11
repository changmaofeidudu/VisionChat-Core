import io
import json
import unittest
from dataclasses import replace
from unittest.mock import patch
from urllib.error import HTTPError
from PIL import Image,ImageDraw,ImageFont
from adapters.vision import Vision,blank,same_draft_frame
from adapters.calibration import recommended_boxes, resolve_vision_boxes
from core.config import ModelConfig
from core.llm import ModelClient


class SmartCalibration(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (1000, 1000), "white")
        self.local = recommended_boxes(self.image.size)
        self.regions = {key: rect[:] for key, rect in self.local.items()}
        self.regions["title"][0] += 10
        self.client = ModelClient(ModelConfig(
            api_key="text-key", vision_api_key="vision-key",
            vision_base_url="https://vision.example.test/v1", vision_model="vision-model",
        ))

    def mock_result(self, content):
        return {"choices": [{"message": {"content": content}}]}

    def test_vision_requests_configured_model_and_accepts_seven_boxes(self):
        with patch.object(self.client, "_post_chat", return_value=self.mock_result(json.dumps(self.regions))) as post:
            boxes, problem = resolve_vision_boxes(self.image, self.local, self.client.detect_ui_boxes_with_vision)
        self.assertIsNone(problem)
        self.assertEqual(boxes, self.regions)
        self.assertEqual(post.call_args.kwargs["model"], "vision-model")
        self.assertEqual(post.call_args.kwargs["api_key"], "vision-key")
        self.assertEqual(post.call_args.kwargs["base_url"], "https://vision.example.test/v1")
        content = post.call_args.args[0][0]["content"]
        self.assertTrue(content[1]["image_url"]["url"].startswith("data:image/png;base64,"))

    def test_invalid_vision_json_or_geometry_falls_back_to_local(self):
        encoded = json.dumps(self.regions)
        cases = [
            "```json\n" + encoded + "\n```", encoded[:-1] + ',"row":[0,0,100,100]}',
            json.dumps({"send": self.regions["send"]}),
            json.dumps(dict(self.regions, send=[930, 918, 1001, 982])),
            json.dumps(dict(self.regions, send=[208, 101, 980, 985])),
            json.dumps(dict(self.regions, send=[930, 918, True, 982])),
            json.dumps(dict(self.regions, draft=[246, 808, 248, 810])),
            json.dumps(dict(self.regions, draft=[246, 808, 982, 980])),
        ]
        for content in cases:
            with self.subTest(content=content), patch.object(self.client, "_post_chat", return_value=self.mock_result(content)):
                boxes, problem = resolve_vision_boxes(self.image, self.local, self.client.detect_ui_boxes_with_vision)
                self.assertEqual(boxes, self.local)
                self.assertTrue(problem)

    def test_vision_without_key_returns_local_without_posting(self):
        client = ModelClient(replace(self.client.cfg, api_key="", vision_api_key=""))
        with patch.object(client, "_post_chat") as post:
            boxes, problem = resolve_vision_boxes(self.image, self.local, client.detect_ui_boxes_with_vision)
        self.assertEqual(boxes, self.local)
        self.assertIn("API Key", problem)
        post.assert_not_called()

    def test_http_auth_and_balance_errors_remain_actionable(self):
        for status, advice in ((401, "检查密钥"), (402, "充值")):
            with self.subTest(status=status):
                def failed(*args, **kwargs):
                    body = io.BytesIO(b'{"error":{"message":"Bearer vision-key"}}')
                    raise HTTPError("https://vision.example.test/v1", status, "error", None, body)

                with patch.object(self.client, "_post_chat", side_effect=failed):
                    boxes, problem = resolve_vision_boxes(self.image, self.local, self.client.detect_ui_boxes_with_vision)
                    connected, diagnostic = self.client.test_connection()
                self.assertEqual(boxes, self.local)
                self.assertFalse(connected)
                for message in (problem, diagnostic):
                    self.assertIn(f"HTTP {status}", message)
                    self.assertIn(advice, message)
                    self.assertNotIn("vision-key", message)


class ScreenFixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ocr=Vision()

    def test_draft_blink_accepts_wider_caret_and_rejects_text(self):
        empty = Image.new("RGB", (120, 65), "white")
        for width in (2, 3):
            with self.subTest(width=width):
                caret = empty.copy()
                ImageDraw.Draw(caret).rectangle((12, 9, 11 + width, 50), fill="#07c160")
                self.assertTrue(same_draft_frame(caret, empty))
                self.assertTrue(blank(caret, empty))

        antialiased = caret.copy()
        ImageDraw.Draw(antialiased).line((15, 9, 15, 50), fill="#adebd0")
        self.assertTrue(same_draft_frame(antialiased, empty))

        for marks in (
            ((12, 9, 17, 26),),
            ((12, 9, 15, 26),),
            ((12, 9, 14, 51),),
            ((12, 9, 13, 11), (12, 15, 13, 26)),
        ):
            with self.subTest(marks=marks):
                typed = empty.copy()
                draw = ImageDraw.Draw(typed)
                for mark in marks:
                    draw.rectangle(mark, fill="black")
                self.assertFalse(same_draft_frame(typed, empty))
                self.assertFalse(blank(typed, empty))

    def test_red_number(self):
        font=ImageFont.truetype("arialbd.ttf",19)
        for color,digit,expected in [("#ef3b39","2",2),("#ef3b39","",None),("#aaaaaa","2",None)]:
            im=Image.new("RGB",(40,32),"#f0f0f0")
            d=ImageDraw.Draw(im)
            d.ellipse((6,3,31,28),fill=color)
            if digit:
                d.text((19,16),digit,font=font,fill="white",anchor="mm")
            self.assertEqual(self.ocr.badge(im),expected)
    def test_draft_and_bubble(self):
        im=Image.new("RGB",(240,100),"#ededed")
        d=ImageDraw.Draw(im)
        d.rounded_rectangle((18,12,136,54),radius=5,fill="white")
        font=ImageFont.truetype("arial.ttf",21)
        d.text((27,17),"Hello",font=font,fill="black")
        boxes=self.ocr.bubbles(im)
        self.assertEqual([s[-1] for s in boxes],["in"])
        self.assertEqual(self.ocr.read(im.crop((19,14,134,52))),"Hello")
        draft=Image.new("RGB",(260,70),"white")
        self.assertTrue(blank(draft,draft))
        changed=draft.copy()
        ImageDraw.Draw(changed).text((3,5),"Draft",font=font,fill="black")
        self.assertFalse(blank(changed,draft))
