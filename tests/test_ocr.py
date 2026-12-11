import unittest
from PIL import Image, ImageDraw, ImageFont
from imvision.ocr import Line, Timeline, recognize


class Preview(unittest.TestCase):
    def test_text_left_right(self):
        image = Image.new("RGB", (700, 220), "white")
        draw = ImageDraw.Draw(image)
        font = ImageFont.truetype("arial.ttf", 28)
        draw.text((16, 20), "Delivery status", font=font, fill="black")
        draw.text((535, 126), "Hello", font=font, fill="black")
        lines = recognize(image)
        self.assertTrue(any(x.side == "客户侧" and "delivery" in x.text.lower() for x in lines), lines)
        self.assertTrue(any(x.side == "自己侧" and "hello" in x.text.lower() for x in lines), lines)

    def test_append_and_scroll(self):
        a,b,c = [Line("客户侧", t, 95) for t in ("你好", "发货吗", "你好")]
        tracker = Timeline()
        self.assertEqual(tracker.update([a,b])[1], [])
        self.assertEqual(tracker.update([a,b,c])[1], [c])
        self.assertEqual(tracker.update([a,b,c])[1], [])
        self.assertEqual(tracker.update([b,c])[1], [])
        self.assertEqual(tracker.update([Line("客户侧","另一个窗口",90)])[1], [])

    def test_dark_im_short_outgoing_bubbles(self):
        image = Image.new("RGB", (482, 135), "#202020")
        draw = ImageDraw.Draw(image)
        font = ImageFont.truetype("arial.ttf", 14)
        for top, text in [(15, "1231"), (72, "5678")]:
            draw.rounded_rectangle((364, top, 423, top+35), radius=5, fill="#3bc68b")
            draw.text((375, top+7), text, font=font, fill="#171717")
        mine = [ln.text.replace(" ", "") for ln in recognize(image) if ln.side == "自己侧"]
        self.assertEqual(mine, ["1231", "5678"])
