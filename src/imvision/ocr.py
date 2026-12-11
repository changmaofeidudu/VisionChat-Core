from dataclasses import dataclass
import re
from collections import Counter

from PIL import ImageOps, Image
from adapters.vision import Vision


@dataclass(frozen=True)
class Line:
    side: str
    text: str
    confidence: int | None


def spans(flags):
    start = None
    for i, value in enumerate([*flags, False]):
        if value and start is None:
            start = i
        elif not value and start is not None:
            yield start, i
            start = None


def green_bubbles(image):
    # Sample only the right side. Find dense, nearly rectangular green backgrounds
    # and ignore the narrow tail. Coordinates returned refer to the original image.
    step = 3
    small = image.convert("RGB").resize((max(1, image.width // step), max(1, image.height // step)), Image.Resampling.NEAREST)
    width, height = small.size
    left = width // 3
    mask = bytearray(width * height)
    for y in range(height):
        for x in range(left, width):
            r, g, b = small.getpixel((x, y))
            if g > 110 and g-r > 35 and g-b > 32:
                mask[y*width+x] = 1
    for top, bottom in spans([sum(mask[y*width:(y+1)*width]) >= 6 for y in range(height)]):
        if bottom-top < 5:
            continue
        columns = [sum(mask[top*width+x:bottom*width+x:width]) >= .57*(bottom-top) for x in range(width)]
        for x1, x2 in spans(columns):
            if x2-x1 < 7 or x2 < .63*width:
                continue
            if sum(sum(mask[y*width+x1:y*width+x2]) for y in range(top,bottom)) < .68*(x2-x1)*(bottom-top):
                continue
            yield (round(x1*image.width/width), round(top*image.height/height),
                   round(x2*image.width/width), round(bottom*image.height/height))


def has_incoming_bubble(image):
    """Check for a dark-theme IM text bubble separate from the left avatar."""
    gray = ImageOps.grayscale(image)
    width, height = gray.size
    if width < 220 or not 28 <= height <= 250:
        return False
    top = gray.crop((0, 0, width, 3))
    background = Counter(top.get_flattened_data()).most_common(1)[0][0]
    if background > 66:
        return False
    middle_top, middle_end = height // 3, height * 2 // 3
    first, last = int(min(height, 72) * .88), int(width * .6)
    band = gray.crop((first, middle_top, last, middle_end))
    neutral = Counter(n for n in band.get_flattened_data() if background + 8 <= n <= background + 32)
    if not neutral:
        return False
    shade = neutral.most_common(1)[0][0]
    columns = [sum(gray.getpixel((x, y)) == shade for y in range(middle_top,middle_end))
               >= .4 * (middle_end-middle_top) for x in range(first, last)]
    for x1,x2 in spans(columns):
        if first+x1 > min(width*.22, 160) or x2-x1 < 13:
            continue
        bubble = gray.crop((first+x1, middle_top, min(width, first+x2+16), middle_end))
        if sum(pixel >= 120 for pixel in bubble.get_flattened_data()) >= 10:
            return True
    return False


def recognize(image, vision=None):
    """Read a chat pane and label detected lines by their horizontal position."""
    vision = vision if vision is not None else Vision()
    width, height = image.size
    if not width or not height:
        return []
    grey = ImageOps.grayscale(image)
    if grey.resize((1, 1)).getpixel((0, 0)) < 100:
        grey = ImageOps.invert(grey)
    grey.thumbnail((3200, 3200), Image.Resampling.LANCZOS)
    lines = []
    bubbles = []
    for x1, y1, x2, y2 in green_bubbles(image):
        crop = image.crop((x1 + 3, y1 + 3, x2 - 3, y2 - 3))
        text = vision.read(crop, single=True)
        if text:
            lines.append(((y1 + y2) / 2, Line("自己侧", text, None)))
            bubbles.append((x1, y1, x2, y2))
    result = vision.engine(grey.convert("RGB"), use_cls=False)
    texts = result.txts if result.txts is not None else ()
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        boxes = ()
    scores = result.scores if result.scores is not None else ()
    for raw, box, score in zip(texts, boxes, scores):
        text = re.sub(r"(?<=[\u3400-\u9fff])\s+(?=[\u3400-\u9fff])", "", raw.strip())
        if not text:
            continue
        x1, x2 = min(box[:, 0]), max(box[:, 0])
        y1, y2 = min(box[:, 1]), max(box[:, 1])
        cx = (x1 + x2) * width / (2 * grey.width)
        cy = (y1 + y2) * height / (2 * grey.height)
        if any(a <= cx <= c and b <= cy <= d for a, b, c, d in bubbles):
            continue
        side = "待核对"
        if score >= vision.min_score:
            if x1 < grey.width * .32 and x2 < grey.width * .72:
                side = "客户侧"
            elif x2 > grey.width * .68 and x1 > grey.width * .28:
                side = "自己侧"
        lines.append((cy, Line(side, text, round(score * 100))))
    return [line for _, line in sorted(lines, key=lambda item: item[0])]


class Timeline:
    """Only mark an appended suffix when the previously visible tail remains."""
    def __init__(self):
        self.previous = []

    def update(self, lines):
        keys = [(x.side, "".join(x.text.split())) for x in lines]
        previous, self.previous = self.previous, keys
        if not previous or not keys:
            return "建立基线", []
        for length in range(min(len(previous), len(keys)), 0, -1):
            if previous[-length:] == keys[:length]:
                return "对照上次画面", lines[length:]
        return "画面已变化，重新建立基线", []
