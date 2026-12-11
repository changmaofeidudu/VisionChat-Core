"""Read-only CLI for replaying desktop chat decisions."""
from argparse import ArgumentParser
from contextlib import closing
from dataclasses import asdict
import base64
from io import BytesIO
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from core.config import ConfigManager, configure_development_base
from core.operations import prepare_data
from core.session import ReplyEngine
from core.store import StateStore


def print_result(value):
    print(json.dumps(value, ensure_ascii=False, indent=2))


def replay(base, message, contact, cloud=False, media=None):
    mgr = ConfigManager(base)
    with closing(StateStore(base / "runtime-data" / "preview.db")) as store:
        engine = ReplyEngine(mgr, store)
        cfg = engine.cfg.models
        cfg.enabled = cloud and cfg.enabled
        cfg.api_key = os.environ.get("VISIONCHAT_TEXT_API_KEY") or cfg.api_key
        cfg.vision_api_key = os.environ.get("VISIONCHAT_VISION_API_KEY") or cfg.vision_api_key
        if cloud and not cfg.enabled:
            raise ValueError("请先在本地配置中启用 models.enabled")
        decision = engine.decide(contact, message, preview=True, image_b64=media)
        return asdict(decision)


def inspect_image(image, base, args):
    from imvision.ocr import recognize

    lines = recognize(image)
    result = {"size": image.size, "lines": [asdict(line) for line in lines]}
    if lines and lines[-1].side == "客户侧":
        result["decision"] = replay(base, lines[-1].text, args.contact, args.cloud)
    else:
        result["decision"] = {
            "action": "handoff",
            "reason": "末条消息方向或 OCR 置信度不足，交由人工核对",
        }
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=ROOT / ".visionchat",
                        help="local configuration and state directory")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init", help="copy example config and CSVs if missing")
    text = commands.add_parser("text", help="replay a sample message")
    text.add_argument("message")
    text.add_argument("--media", type=Path, help="explicitly submit a sample media image with --cloud")
    scan = commands.add_parser("image", help="OCR a cropped chat-pane image and replay its last incoming line")
    scan.add_argument("file", type=Path)
    live = commands.add_parser("capture", help="capture a verified Windows chat client and inspect its chat pane")
    live.add_argument("--title", required=True)
    live.add_argument("--process", required=True)
    live.add_argument("--region", required=True, type=int, nargs=4,
                      metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"), help="chat pane in client pixels")
    layout = commands.add_parser("layout", help="locate seven regions from a full client screenshot")
    layout.add_argument("file", type=Path)
    layout.add_argument("--dpi", type=int, default=96)
    for command in (text, scan, live):
        command.add_argument("--contact", default="示例访客")
    for command in (text, scan):
        command.add_argument("--cloud", action="store_true", help="allow configured cloud inference")
    live.set_defaults(cloud=False)
    args = parser.parse_args()
    base = args.workspace.expanduser().resolve()
    try:
        configure_development_base(base)
        prepare_data(base)
        if args.command == "init":
            print_result({"config": "config/config.json", "workspace": str(base)})
            return
        if args.command == "text":
            media = None
            if args.media:
                from PIL import Image

                if not args.cloud:
                    raise ValueError("--media 需要 --cloud")
                with Image.open(args.media) as source:
                    image = source.convert("RGB")
                    image.thumbnail((1280, 1280))
                    buffer = BytesIO()
                    image.save(buffer, format="JPEG")
                media = base64.b64encode(buffer.getvalue()).decode("ascii")
            print_result(replay(base, args.message, args.contact, args.cloud, media))
            return
        if args.command == "capture":
            if sys.platform != "win32":
                raise ValueError("实时窗口抓屏需要 Windows")
            from imvision.screen import enable_dpi

            enable_dpi()
            from adapters.desktop import capture_client, verified_window

            window = verified_window(args.title, args.process)
            left, top, right, bottom = args.region
            width, height = window.size
            if not (0 <= left < right <= width and 0 <= top < bottom <= height):
                raise ValueError("--region 必须是窗口客户区内的有效矩形")
            print_result(inspect_image(capture_client(window).crop(args.region), base, args))
            return

        from PIL import Image

        with Image.open(args.file) as source:
            image = source.convert("RGB")
        if args.command == "layout":
            from adapters.calibration import detect_boxes

            if args.dpi <= 0:
                raise ValueError("--dpi 必须大于零")
            boxes = detect_boxes(image, dpi=args.dpi)
            print_result({"size": image.size, "dpi": args.dpi, "boxes": boxes})
        else:
            print_result(inspect_image(image, base, args))
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"VisionChat-Core: {exc}\n")


if __name__ == "__main__":
    main()
