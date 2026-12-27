"""Make the clean pixel-art assets for the pixel demo, once.

    python -m final_project.demo.prepare_assets

Reads the original files in final_project/demo/assets/ and writes:
    bg.png                      the lakeside background
    bunny_idle.png, bunny_thinking.png, bunny_happy.png, bunny_wave.png
                                the four poses of the sprite sheet, cropped and padded
                                to one size, aligned at the bottom
    bunny_fallback.png          the first frame of the fishing gif
    bunny_head.png              a square crop of the idle bunny's head, for the chat avatar

The outer background is removed with a flood fill from the image edges only, so
the white body of the bunny (inside its dark outline) stays white. Sheets that
are already transparent go through the same steps; faint semi-transparent noise
around the poses is cleared. Any missing source is skipped: the app works
without these files.
"""
from collections import deque
from pathlib import Path

from PIL import Image

ASSETS = Path(__file__).resolve().parent / "assets"
BG_SRC = "Pastel Pixel Lakeside Forest.png"
SHEET_SRC = "Pixel Bunny Fishing Sprite Sheet.png"
GIF_SRC = "Bunny Fishing Animation Frames.gif"
POSES = ["idle", "thinking", "happy", "wave"]
WHITE = 235          # a pixel at least this bright in every channel counts as background white
ALPHA_MIN = 60       # pixels fainter than this are treated as empty


def is_background(p):
    r, g, b, a = p
    return a < ALPHA_MIN or (r >= WHITE and g >= WHITE and b >= WHITE)


def remove_outer_background(img):
    """Flood fill from every edge pixel over background pixels and make them transparent."""
    img = img.convert("RGBA")
    w, h = img.size
    px = img.load()
    seen = bytearray(w * h)
    queue = deque()
    for x in range(w):
        queue.extend([(x, 0), (x, h - 1)])
    for y in range(h):
        queue.extend([(0, y), (w - 1, y)])
    while queue:
        x, y = queue.popleft()
        i = y * w + x
        if seen[i] or not is_background(px[x, y]):
            continue
        seen[i] = 1
        px[x, y] = (0, 0, 0, 0)
        if x > 0:
            queue.append((x - 1, y))
        if x < w - 1:
            queue.append((x + 1, y))
        if y > 0:
            queue.append((x, y - 1))
        if y < h - 1:
            queue.append((x, y + 1))
    for y in range(h):                      # stray faint pixels left by resampling
        for x in range(w):
            if px[x, y][3] < ALPHA_MIN:
                px[x, y] = (0, 0, 0, 0)
    return img


def find_poses(img, count=4, min_pixels=3, max_gap=30):
    """Column ranges of the poses, split at empty columns; small gaps inside a pose are bridged."""
    w, h = img.size
    alpha = img.getchannel("A").load()
    filled = [sum(1 for y in range(h) if alpha[x, y] > 0) >= min_pixels for x in range(w)]
    runs, start, gap = [], None, 0
    for x, f in enumerate(filled + [False] * (max_gap + 1)):
        if f:
            if start is None:
                start = x
            gap, end = 0, x + 1
        elif start is not None:
            gap += 1
            if gap > max_gap:
                runs.append((start, end))
                start = None
    runs = sorted(sorted(runs, key=lambda r: r[1] - r[0], reverse=True)[:count])
    if len(runs) != count:
        raise SystemExit(f"found {len(runs)} poses in the sprite sheet, expected {count}")
    return runs


def crop_tight(img):
    box = img.getchannel("A").getbbox()
    return img.crop(box) if box else img


def pad_bottom(images):
    """Same canvas size for every image, horizontally centred, aligned at the bottom."""
    w = max(i.width for i in images)
    h = max(i.height for i in images)
    out = []
    for i in images:
        canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        canvas.paste(i, ((w - i.width) // 2, h - i.height))
        out.append(canvas)
    return out


HEAD_BOX = (0.08, 0.00, 0.70, 0.63)   # left, top, right, bottom of the head in the idle pose, as fractions


def head_icon(idle):
    """Square crop of the bunny's head (ears included), padded to a square, for the chat avatar."""
    w, h = idle.size
    l, t, r, b = HEAD_BOX
    head = crop_tight(idle.crop((int(l * w), int(t * h), int(r * w), int(b * h))))
    side = max(head.size)
    canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    canvas.paste(head, ((side - head.width) // 2, (side - head.height) // 2))
    return canvas.resize((96, 96), Image.NEAREST)


def main():
    done = []
    src = ASSETS / BG_SRC
    if src.exists():
        Image.open(src).convert("RGB").save(ASSETS / "bg.png", optimize=True)
        done.append("bg.png")
    src = ASSETS / SHEET_SRC
    if src.exists():
        sheet = remove_outer_background(Image.open(src))
        poses = [crop_tight(sheet.crop((a, 0, b, sheet.height))) for a, b in find_poses(sheet)]
        for name, img in zip(POSES, pad_bottom(poses)):
            img.save(ASSETS / f"bunny_{name}.png", optimize=True)
            done.append(f"bunny_{name}.png {img.size}")
        head_icon(Image.open(ASSETS / "bunny_idle.png")).save(ASSETS / "bunny_head.png", optimize=True)
        done.append("bunny_head.png")
    src = ASSETS / GIF_SRC
    if src.exists():
        gif = Image.open(src)
        gif.seek(0)
        crop_tight(remove_outer_background(gif.convert("RGBA"))).save(ASSETS / "bunny_fallback.png", optimize=True)
        done.append("bunny_fallback.png")
    print("wrote:", ", ".join(done) or "nothing (no source files found)")


if __name__ == "__main__":
    main()
