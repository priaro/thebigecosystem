"""openrouter.py NAME --prompt TEXT [--ref sheet.png key.png] [--model ID] [--cap 2.00]   one picture from any image model on OpenRouter.
Only one of many ways to make the drawings, see references/image-tools.md. IT COSTS MONEY.
Reads the key from the OPENROUTER_API_KEY variable. Saves art/NAME.png. Writes every call to art/ledger.jsonl and stops at the cap."""
import argparse
import base64
import fcntl
import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

URL = "https://openrouter.ai/api/v1/images"
GUESS = 0.10  # dollars counted for a call whose real price is unknown
LEDGER = Path("art/ledger.jsonl")


def spent():
    rows = [json.loads(x) for x in LEDGER.read_text().splitlines() if x.strip()] if LEDGER.exists() else []
    last = {r["id"]: r for r in rows}
    return sum(r["cost"] if r["cost"] is not None else GUESS for r in last.values())


def log(row, cap=None):
    """Add a line. The lock keeps parallel calls together under the cap."""
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with open(LEDGER.with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if cap is not None and spent() + GUESS > cap:
            sys.exit(f"stopped: ${spent():.2f} used, the cap is ${cap:.2f}")
        with open(LEDGER, "a") as f:
            f.write(json.dumps(row) + "\n")


def as_url(path):
    """Picture on white, at most 1600 px: some models turn transparency into black."""
    from PIL import Image
    im = Image.open(path).convert("RGBA")
    page = Image.new("RGBA", im.size, "white")
    page.alpha_composite(im)
    page.thumbnail((1600, 1600))
    b = io.BytesIO()
    page.convert("RGB").save(b, "PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("name")
    a.add_argument("--prompt", required=True)
    a.add_argument("--ref", nargs="*", default=[])
    a.add_argument("--model", default="bytedance-seed/seedream-5-5")
    a.add_argument("--size", default="2K")
    a.add_argument("--aspect", default="16:9")
    a.add_argument("--cap", type=float, default=2.0)
    o = a.parse_args()
    key = os.environ.get("OPENROUTER_API_KEY") or sys.exit("OPENROUTER_API_KEY is not set")
    out = Path("art") / f"{o.name}.png"
    if not re.fullmatch(r"[\w.-]+", o.name) or out.exists():
        sys.exit(f"{out}: choose a new, simple name")
    body = {"model": o.model, "prompt": o.prompt, "n": 1, "resolution": o.size, "aspect_ratio": o.aspect, "output_format": "png"}
    if o.ref:
        body["input_references"] = [{"type": "image_url", "image_url": {"url": as_url(r)}} for r in o.ref]
    row = {"id": str(time.time_ns()), "name": o.name, "model": o.model, "refs": o.ref, "prompt": o.prompt, "cost": None}
    log(row, o.cap)
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=400) as r:
            res = json.load(r)
    except urllib.error.HTTPError as e:
        if e.code < 500:
            log({**row, "cost": 0})
        sys.exit(f"OpenRouter said {e.code}: {e.read().decode(errors='replace')[:300]}")
    except urllib.error.URLError as e:
        sys.exit(f"no connection to OpenRouter: {e.reason}")
    out.write_bytes(base64.b64decode(res["data"][0]["b64_json"]))
    cost = (res.get("usage") or {}).get("cost")
    log({**row, "cost": cost})
    print(f"{out}  cost ${cost}  total ${spent():.3f} of ${o.cap:.2f}")


if __name__ == "__main__":
    main()
