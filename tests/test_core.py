import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from core.operations import prepare_data
from imvision.config import load
from imvision.session import Session


class Workflow(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        prepare_data(self.root)
        self.settings = load(self.root / "config")
        self.s = Session(self.settings)

    def test_templates(self):
        self.assertEqual((len(self.settings.faq), len(self.settings.risks)), (3, 3))

    def test_debounce_restarts(self):
        self.s.receive("你好", 0)
        self.s.receive("什么时候发货", 4)
        self.assertIsNone(self.s.tick(6))
        self.assertIn("订单页面", self.s.tick(10).text)
        self.assertIsNone(self.s.tick(20))

    def test_handoff_cancels_and_latches(self):
        self.s.receive("发货", 0)
        event = self.s.receive("我要退款", 1)
        self.assertEqual(event.kind, "human")
        self.assertIn("我要退款", event.original)
        self.assertIsNone(self.s.tick(20))
        self.assertIsNone(self.s.receive("你好", 21))
        self.s.resume()
        self.s.receive("你好", 22)
        self.assertEqual(self.s.tick(28).kind, "faq")

    def test_fourth_turn(self):
        for i in range(3):
            self.s.receive("你好", 10*i)
            self.assertEqual(self.s.tick(10*i+6).kind, "faq")
        self.assertEqual(self.s.receive("你好", 32).kind, "human")

    def test_ambiguous_and_unsafe(self):
        for msg in ["你好，这个适合新生儿吗", "有货吗", "怎么下单", "包邮吗，能明天到吗", "不包邮吗我要赔偿", "这款保证有库存吗"]:
            with self.subTest(msg=msg):
                s = Session(self.settings)
                e = s.receive(msg, 0) or s.tick(6)
                self.assertEqual(e.kind, "human")

    def test_csv_error_names_row(self):
        with TemporaryDirectory() as folder:
            cfg = Path(folder) / "config"
            prepare_data(Path(folder))
            with (cfg / "faq.csv").open("a", encoding="utf-8") as out:
                out.write("\n测试,拼音,回复,1\n")
            with self.assertRaisesRegex(ValueError, "faq.csv.*行"):
                load(cfg)

if __name__ == "__main__":
    unittest.main()
