"""Render docs/demo.gif: a replay of a real Claude Code + veil session (2026-12-04).

All text is copied from that session: the prompt, veil's tool results, and the
replies.txt it wrote. Only the layout and timing are drawn here.
"""

import re
import textwrap

from PIL import Image, ImageDraw, ImageFont

W, H = 980, 600
PAD = 22
FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 15)
BOLD = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 15)
TITLE = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 17)
LINE = 21
COLS = 98

BG, FG, DIM = (13, 13, 15), (220, 220, 220), (130, 130, 135)
GREEN, AMBER, REAL, BLUE = (80, 200, 120), (255, 190, 70), (110, 220, 140), (120, 170, 255)

PROMPT = (
    "Use only the veil tools: read customer_emails.txt, write a short polite reply "
    "to each customer, and save them with veil as replies.txt."
)
READ_RESULT = (
    "From: <PERSON_1> <<EMAIL_1>>  Subject: Refund still not received. "
    "I still haven't received my refund of 89 EUR. My IBAN is <IBAN_1>. "
    "You can call me on <PHONE_1>.  "
    "From: <PERSON_2> <<EMAIL_2>>  Subject: Wrong delivery address. "
    "Please send it to <ADDRESS_1>. My phone is <PHONE_2>.  "
    "From: <PERSON_3> <<EMAIL_3>>  Subject: Card charged twice. "
    "I was charged twice on my card <CREDIT_CARD_1> for order A-88213."
)
WRITE_ARGS = (
    'path: "replies.txt", content: "To: <PERSON_1> <<EMAIL_1>>  Dear <PERSON_1>, '
    "thank you for contacting us, and we apologise for the delay with your refund "
    "of 89 EUR... Dear <PERSON_2>, ...we have noted the new delivery address "
    '(<ADDRESS_1>)... Dear <PERSON_3>, ...the duplicate charge on order A-88213..."'
)
FILE_LINES = [
    "To: Sarah Martin <sarah.martin@gmail.com>",
    "Dear Sarah Martin,",
    "Thank you for contacting us, and we apologise for the delay with your",
    "refund of 89 EUR...",
    "---",
    "To: Karim Ben Salah <karim.bensalah@yahoo.fr>",
    "Dear Karim Ben Salah,",
    "...We have noted the new delivery address (14 rue Ibn Khaldoun, Ariana)",
    "---",
    "To: John O'Connor <j.oconnor@outlook.com>",
    "Dear John O'Connor,",
    "...the duplicate charge on order A-88213...",
]
REAL_VALUES = [
    "Sarah Martin", "sarah.martin@gmail.com", "Karim Ben Salah", "karim.bensalah@yahoo.fr",
    "14 rue Ibn Khaldoun, Ariana", "John O'Connor", "j.oconnor@outlook.com",
]


def wrap(text: str, indent: int = 2) -> list[str]:
    return textwrap.wrap(text, COLS - indent, break_on_hyphens=False)


def draw_colored(d: ImageDraw.ImageDraw, x: int, y: int, text: str, base, highlight=None) -> None:
    """Draw text, coloring placeholders amber or real values green."""
    if highlight == "placeholders":
        parts = re.split(r"(<[A-Z_]+_\d+>)", text)
        spans = [(p, AMBER if re.fullmatch(r"<[A-Z_]+_\d+>", p) else base) for p in parts]
    elif highlight == "real":
        pattern = "(" + "|".join(re.escape(v) for v in REAL_VALUES) + ")"
        spans = [(p, REAL if p in REAL_VALUES else base) for p in re.split(pattern, text)]
    else:
        spans = [(text, base)]
    for part, color in spans:
        if part:
            d.text((x, y), part, font=FONT, fill=color)
            x += d.textlength(part, font=FONT)


def frame(blocks, caption: str, caption_color) -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    # window chrome
    d.rectangle([0, 0, W, 34], fill=(32, 32, 36))
    for i, c in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        d.ellipse([14 + i * 20, 11, 26 + i * 20, 23], fill=c)
    d.text((W // 2 - 150, 8), "Claude Code  +  veil (MCP)", font=TITLE, fill=DIM)
    # caption bar
    d.rectangle([0, H - 44, W, H], fill=(24, 24, 28))
    d.text((PAD, H - 34), caption, font=TITLE, fill=caption_color)
    y = 50
    for kind, payload in blocks:
        if kind == "prompt":
            d.rectangle([0, y - 3, W, y + LINE * len(payload) + 1], fill=(40, 40, 44))
            for i, line in enumerate(payload):
                d.text((PAD, y + i * LINE), ("> " if i == 0 else "  ") + line, font=FONT, fill=FG)
            y += LINE * len(payload) + 12
        elif kind == "call":
            d.ellipse([PAD, y + 6, PAD + 8, y + 14], fill=GREEN)
            d.text((PAD + 16, y), payload, font=BOLD, fill=FG)
            y += LINE
        elif kind in ("result", "args"):
            hl = "placeholders"
            for line in payload:
                draw_colored(d, PAD + 16, y, line, DIM if kind == "args" else FG, hl)
                y += LINE
            y += 8
        elif kind == "ok":
            d.text((PAD + 16, y), payload, font=FONT, fill=GREEN)
            y += LINE + 10
        elif kind == "shell":
            d.text((PAD, y), payload, font=BOLD, fill=BLUE)
            y += LINE + 4
        elif kind == "file":
            for line in payload:
                draw_colored(d, PAD, y, line, FG, "real")
                y += LINE
        elif kind == "text":
            for line in payload:
                d.text((PAD, y), line, font=FONT, fill=FG)
                y += LINE
    return img


def build() -> None:
    frames: list[Image.Image] = []
    durations: list[int] = []

    def add(img, ms):
        frames.append(img)
        durations.append(ms)

    prompt_lines = wrap(PROMPT, 2)
    cap1 = ("You ask Claude to answer three customer emails", FG)
    # 1. typing the prompt
    full = PROMPT
    for n in range(0, len(full) + 1, 6):
        add(frame([("prompt", wrap(full[:n] or " ", 2))], *cap1), 45)
    add(frame([("prompt", prompt_lines)], *cap1), 900)

    # 2. read through veil
    read_call = ("call", 'veil - read_file_redacted (MCP)(path: "customer_emails.txt")')
    read_res = ("result", wrap(READ_RESULT, 18))
    cap2 = ("What Claude receives: placeholders only. No names, emails, IBAN or card.", AMBER)
    base = [("prompt", prompt_lines), read_call]
    add(frame(base, *cap2), 700)
    add(frame([*base, read_res], *cap2), 4200)

    # 3. write through veil
    write_call = ("call", "veil - write_file_restored (MCP)")
    write_args = ("args", wrap(WRITE_ARGS, 18))
    ok = ("ok", '"Wrote replies.txt (1045 characters), restored 10 placeholders."')
    cap3 = ("Claude writes with placeholders. veil puts the real values back on disk.", AMBER)
    base = [("prompt", prompt_lines), read_call, read_res, write_call, write_args]
    add(frame(base, *cap3), 3000)
    add(frame([*base, ok], *cap3), 2600)

    # 4. the file on disk
    cap4 = ("The file on your disk has the real values. The model provider never saw them.", REAL)
    shell = ("shell", "> type examples\\mcp_demo\\replies.txt")
    add(frame([shell], *cap4), 600)
    for i in range(1, len(FILE_LINES) + 1):
        add(frame([shell, ("file", FILE_LINES[:i])], *cap4), 110)
    add(frame([shell, ("file", FILE_LINES)], *cap4), 5000)

    frames[0].save(
        "demo.gif",
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    print(f"{len(frames)} frames, {sum(durations) / 1000:.1f} s")


if __name__ == "__main__":
    build()
