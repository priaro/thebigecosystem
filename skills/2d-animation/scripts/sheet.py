"""sheet.py OUT.png COLS TILE_WIDTH picture...   contact sheet of drawings with their names."""
import sys
from pathlib import Path
from PIL import Image, ImageDraw

if len(sys.argv) < 5:
    sys.exit(__doc__)
out, cols, width, files = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:]


def tile(path):
    im = Image.open(path).convert("RGBA")
    page = Image.new("RGBA", im.size, "white")
    page.alpha_composite(im)
    return page.convert("RGB").resize((width, round(im.height * width / im.width)))


tiles = [tile(f) for f in files]
rows = [tiles[i:i + cols] for i in range(0, len(tiles), cols)]
heights = [max(t.height for t in r) + 20 for r in rows]
sheet = Image.new("RGB", (width * cols, sum(heights)), "#777777")
draw, y = ImageDraw.Draw(sheet), 0
for i, (row, h) in enumerate(zip(rows, heights)):
    for x, im in enumerate(row):
        sheet.paste(im, (x * width, y + 20))
        draw.text((x * width + 4, y + 4), Path(files[i * cols + x]).stem, fill="white")
    y += h
sheet.save(out)
print(out)
