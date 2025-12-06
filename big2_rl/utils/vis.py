from io import BytesIO
from typing import Iterable, List, Tuple

from PIL import Image, ImageDraw, ImageFont

from big2_rl.game.cards import SUIT_ORDER, card_str, suit

BG_COLOR = (255, 255, 255)
BORDER_COLOR = (30, 30, 30)
RED = (214, 62, 62)
BLACK = (30, 30, 30)
SUIT_SYMBOL = {"D": "♦", "H": "♥", "C": "♣", "S": "♠"}
SUIT_COLOR = {"D": RED, "H": RED, "C": BLACK, "S": BLACK}

# canonical card sizes so everything looks consistent
CARD_SIZE_MAIN = (80, 120)   # main in-hand cards / preview / table pile
CARD_SIZE_TABLE_BACK = (38, 55)  # small backs for opponents


def _get_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except Exception:
        return ImageFont.load_default()


def render_card(card: int, size: Tuple[int, int] = CARD_SIZE_MAIN) -> Image.Image:
    """Render a single card with layout that scales nicely for any size."""
    w, h = size
    img = Image.new("RGB", (w, h), BG_COLOR)
    draw = ImageDraw.Draw(img)

    # Layout parameters as fractions of card size
    border = int(min(w, h) * 0.06)
    radius = int(min(w, h) * 0.12)
    line_width = max(2, int(min(w, h) * 0.03))
    idx_font_size = max(10, int(h * 0.19))     # corner rank/suit
    center_font_size = max(14, int(h * 0.42))  # big center suit
    gap_idx_suit = int(h * 0.02)

    # Rounded border
    draw.rounded_rectangle(
        (border, border, w - border, h - border),
        radius=radius,
        outline=BORDER_COLOR,
        width=line_width,
        fill=BG_COLOR,
    )

    r = card_str(card)[:-1]
    s = SUIT_ORDER[suit(card)]
    sym = SUIT_SYMBOL[s]
    color = SUIT_COLOR[s]

    font_small = _get_font(idx_font_size)
    font_center = _get_font(center_font_size)

    def text_size(f: ImageFont.ImageFont, txt: str) -> Tuple[int, int]:
        bbox = f.getbbox(txt)
        return bbox[2] - bbox[0], bbox[3] - bbox[1]

    # Top-left rank and suit
    tl_x = border + int(w * 0.03)
    tl_y = border + int(h * 0.02)
    r_w, r_h = text_size(font_small, r)
    s_w, s_h = text_size(font_small, sym)

    draw.text((tl_x, tl_y), r, font=font_small, fill=color)
    draw.text((tl_x, tl_y + r_h + gap_idx_suit), sym, font=font_small, fill=color)

    # Bottom-right rank and suit
    br_s_x = w - border - int(w * 0.03) - s_w
    br_s_y = h - border - int(h * 0.02) - s_h
    br_r_x = w - border - int(w * 0.03) - r_w
    br_r_y = br_s_y - gap_idx_suit - r_h

    draw.text((br_r_x, br_r_y), r, font=font_small, fill=color)
    draw.text((br_s_x, br_s_y), sym, font=font_small, fill=color)

    # Big center suit
    c_w, c_h = text_size(font_center, sym)
    cx = (w - c_w) / 2
    cy = (h - c_h) / 2
    draw.text((cx, cy), sym, font=font_center, fill=color)

    return img


def render_back_card(size: Tuple[int, int] = CARD_SIZE_MAIN) -> Image.Image:
    """Render the back of a card, also scaling with size."""
    w, h = size
    img = Image.new("RGB", (w, h), (40, 90, 160))
    draw = ImageDraw.Draw(img)

    border = int(min(w, h) * 0.06)
    radius = int(min(w, h) * 0.12)
    line_width = max(2, int(min(w, h) * 0.03))
    icon_font_size = max(14, int(h * 0.42))

    draw.rounded_rectangle(
        (border, border, w - border, h - border),
        radius=radius,
        outline=(255, 255, 255),
        width=line_width,
        fill=(40, 90, 160),
    )
    font = _get_font(icon_font_size)
    bbox = font.getbbox("🂠")
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text(((w - tw) / 2, (h - th) / 2), "🂠", font=font, fill=(255, 255, 255))
    return img


def render_hand(
    cards: Iterable[int],
    size_per_card: Tuple[int, int] = CARD_SIZE_MAIN,
    gap: int = 12,
) -> Image.Image:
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


def render_back_row(
    count: int,
    size_per_card: Tuple[int, int] = CARD_SIZE_MAIN,
    gap: int = 12,
) -> Image.Image:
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


def render_stack(
    cards: Iterable[int],
    size_per_card: Tuple[int, int] = CARD_SIZE_MAIN,
    overlap: int = 40,
    back: bool = False,
) -> Image.Image:
    """
    Render a stack of cards with overlap (useful for table piles).
    """
    cards_list: List[int] = list(cards)
    if not cards_list:
        return Image.new("RGB", (200, size_per_card[1]), BG_COLOR)

    cw, ch = size_per_card
    w = cw + max(0, (len(cards_list) - 1) * overlap)
    img = Image.new("RGBA", (w, ch), (0, 0, 0, 0))

    for i, c in enumerate(cards_list):
        ci = render_back_card(size_per_card) if back else render_card(c, size_per_card)
        x = i * overlap
        img.alpha_composite(ci.convert("RGBA"), (x, 0))

    return img.convert("RGB")


def image_bytes(img: Image.Image) -> bytes:
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def render_table_scene(
    my_hand: List[int],
    opp_counts: List[int],
    table_cards: List[int],
    size: Tuple[int, int] = (1100, 720),
    padding: int = 60,
) -> Image.Image:
    """
    Render a top-down 2D table with opponents on three sides and a center pile.
    opp_counts: list of counts for P1, P2, P3 (top, left, right).
    my_hand: player's cards; if empty, the bottom hand row is omitted.
    """
    w, h = size
    table = Image.new("RGB", (w, h), (12, 90, 50))  # green felt
    draw = ImageDraw.Draw(table)

    small_font = _get_font(14)

    def paste_strip(img: Image.Image, x: int, y: int):
        table.paste(img, (x, y), img.convert("RGBA"))

    # Top opponent: P1
    top_y = padding
    if len(opp_counts) > 0 and opp_counts[0] > 0:
        back_top = render_back_row(opp_counts[0], size_per_card=CARD_SIZE_TABLE_BACK, gap=3)
        paste_strip(back_top, (w - back_top.width) // 2, top_y + 24)
        draw.text(
            ((w - back_top.width) // 2, top_y),
            f"P1 ({opp_counts[0]} cards)",
            fill=(255, 255, 255),
            font=small_font,
        )
    elif len(opp_counts) > 0:
        draw.text((w // 2 - 20, top_y), "P1 (0 cards)", fill=(200, 200, 200), font=small_font)

    # Left opponent: P2
    if len(opp_counts) > 1:
        if opp_counts[1] > 0:
            back_left = render_back_row(opp_counts[1], size_per_card=CARD_SIZE_TABLE_BACK, gap=3).rotate(
                90, expand=True
            )
            paste_strip(back_left, padding, (h - back_left.height) // 2)
            draw.text(
                (padding + 10, (h - back_left.height) // 2 - 18),
                f"P2 ({opp_counts[1]} cards)",
                fill=(255, 255, 255),
                font=small_font,
            )
        else:
            draw.text((padding + 10, h // 2 - 18), "P2 (0 cards)", fill=(200, 200, 200), font=small_font)

    # Right opponent: P3
    if len(opp_counts) > 2:
        if opp_counts[2] > 0:
            back_right = render_back_row(opp_counts[2], size_per_card=CARD_SIZE_TABLE_BACK, gap=3).rotate(
                -90, expand=True
            )
            paste_strip(back_right, w - back_right.width - padding, (h - back_right.height) // 2)
            draw.text(
                (w - back_right.width - padding + 10, (h - back_right.height) // 2 - 18),
                f"P3 ({opp_counts[2]} cards)",
                fill=(255, 255, 255),
                font=small_font,
            )
        else:
            draw.text((w - padding - 80, h // 2 - 18), "P3 (0 cards)", fill=(200, 200, 200), font=small_font)

    # Center pile (or empty table label)
    if table_cards:
        pile = render_stack(table_cards, size_per_card=CARD_SIZE_MAIN, overlap=30)
        paste_strip(pile, (w - pile.width) // 2, (h - pile.height) // 2)
    else:
        draw.text(
            (w // 2 - 60, h // 2 - 12),
            "Empty table",
            fill=(210, 210, 210),
            font=_get_font(16),
        )

    # Player hand at bottom (optional)
    if my_hand:
        hand_img = render_hand(my_hand, size_per_card=CARD_SIZE_MAIN, gap=6)
        paste_strip(hand_img, (w - hand_img.width) // 2, h - hand_img.height - padding)
        draw.text(
            ((w - hand_img.width) // 2, h - hand_img.height - padding - 18),
            "You",
            fill=(255, 255, 255),
            font=_get_font(16),
        )

    return table
