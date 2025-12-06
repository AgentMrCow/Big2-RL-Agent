from io import BytesIO
from typing import Iterable, List, Tuple

from PIL import Image, ImageDraw, ImageFont

from big2_rl.game.cards import SUIT_ORDER, card_str, suit

BG_COLOR = (255, 255, 255)
BORDER = (30, 30, 30)
RED = (214, 62, 62)
BLACK = (30, 30, 30)
SUIT_SYMBOL = {"D": "♦", "H": "♥", "C": "♣", "S": "♠"}
SUIT_COLOR = {"D": RED, "H": RED, "C": BLACK, "S": BLACK}


def _get_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except Exception:
        return ImageFont.load_default()


def render_card(card: int, size: Tuple[int, int] = (120, 170)) -> Image.Image:
    w, h = size
    img = Image.new("RGB", (w, h), BG_COLOR)
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([(3, 3), (w - 3, h - 3)], radius=12, outline=BORDER, width=3, fill=BG_COLOR)
    r = card_str(card)[:-1]
    s = SUIT_ORDER[suit(card)]
    sym = SUIT_SYMBOL[s]
    color = SUIT_COLOR[s]
    font_small = _get_font(24)
    font_large = _get_font(48)
    draw.text((12, 8), r, font=font_small, fill=color)
    draw.text((12, 32), sym, font=font_small, fill=color)
    tw = font_small.getbbox(r)[2]
    th = font_small.getbbox(r)[3]
    sw = font_small.getbbox(sym)[2]
    sh = font_small.getbbox(sym)[3]
    draw.text((w - tw - 12, h - th - sh - 6), r, font=font_small, fill=color)
    draw.text((w - sw - 12, h - sh - 6), sym, font=font_small, fill=color)
    cw = font_large.getbbox(sym)[2]
    ch = font_large.getbbox(sym)[3]
    draw.text(((w - cw) / 2, (h - ch) / 2), sym, font=font_large, fill=color)
    return img


def render_hand(cards: Iterable[int], size_per_card: Tuple[int, int] = (120, 170), gap: int = 12) -> Image.Image:
    cards_list: List[int] = list(cards)
    if not cards_list:
        return Image.new("RGB", (200, size_per_card[1]), BG_COLOR)
    cw, ch = size_per_card
    w = len(cards_list) * (cw + gap) - gap
    img = Image.new("RGB", (w, ch), (0, 0, 0, 0))
    x = 0
    for c in cards_list:
        ci = render_card(c, size_per_card)
        img.paste(ci, (x, 0))
        x += cw + gap
    return img


def render_back_row(count: int, size_per_card: Tuple[int, int] = (120, 170), gap: int = 12) -> Image.Image:
    if count <= 0:
        return Image.new("RGB", (200, size_per_card[1]), BG_COLOR)
    cw, ch = size_per_card
    w = count * (cw + gap) - gap
    img = Image.new("RGB", (w, ch), (0, 0, 0, 0))
    x = 0
    back = render_back_card(size_per_card)
    for _ in range(count):
        img.paste(back, (x, 0))
        x += cw + gap
    return img


def render_back_card(size: Tuple[int, int] = (120, 170)) -> Image.Image:
    w, h = size
    img = Image.new("RGB", (w, h), (40, 90, 160))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([(3, 3), (w - 3, h - 3)], radius=12, outline=(255, 255, 255), width=3, fill=(40, 90, 160))
    font = _get_font(32)
    tw, th = font.getbbox("🂠")[2], font.getbbox("🂠")[3]
    draw.text(((w - tw) / 2, (h - th) / 2), "🂠", font=font, fill=(255, 255, 255))
    return img


def image_bytes(img: Image.Image) -> bytes:
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
