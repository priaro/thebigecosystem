"""lips.py VOICE.wav OUT.json [--text "the spoken words"]   mouth name for every frame (24 fps).
With whisper.cpp (whisper-cli + model) the word times are measured. With --text no whisper is needed: the words are
spread over the parts where the voice is loud. Good for short lines; check it by eye.
Mouth names: rest flat uh eh ah oo oh ee fv l. 'rest' = the closed mouth that is in the drawing."""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
import numpy as np

FPS, RATE = 24, 16000
VIS = [("th", "l"), ("sh", "oo"), ("ch", "oo"), ("oo", "oo"), ("ou", "oh"), ("ow", "oh"), ("ee", "ee"), ("ea", "ee"), ("ai", "eh"),
       ("ay", "eh"), ("igh", "ah"), ("m", "flat"), ("b", "flat"), ("p", "flat"), ("f", "fv"), ("v", "fv"), ("w", "oo"), ("r", "uh"),
       ("l", "l"), ("a", "ah"), ("e", "eh"), ("i", "eh"), ("o", "oh"), ("u", "uh"), ("y", "ee"), ("s", "ee"), ("z", "ee"), ("t", "eh"),
       ("d", "eh"), ("n", "uh"), ("g", "uh"), ("k", "uh"), ("c", "uh"), ("j", "oo"), ("x", "ee"), ("q", "oo")]


def shapes(word):
    """Mouth shapes of one written word, in order."""
    w, out = re.sub("[^a-z]", "", word.lower()), []
    if len(w) > 3 and w.endswith("e"):
        w = w[:-1]
    while w:
        for letters, shape in VIS:
            if w.startswith(letters):
                out.append(shape)
                w = w[len(letters):]
                break
        else:
            w = w[1:]
    return [s for i, s in enumerate(out) if i == 0 or s != out[i - 1]] or ["uh"]


def model_path():
    """First whisper.cpp model that exists, or None."""
    given = os.environ.get("WHISPER_MODEL")
    names = [given] if given else ["~/.cache/whisper/ggml-small.en.bin"]
    return next((str(p) for p in (Path(n).expanduser() for n in names) if p.exists()), None)


def measured_words(wav, folder, model):
    subprocess.run(["whisper-cli", "-m", model, "-f", wav, "-ml", "1", "-sow", "-oj", "-of", folder + "/a", "-np"],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    parts = json.loads(Path(folder + "/a.json").read_text(errors="replace"))["transcription"]
    return [(p["text"].strip(), p["offsets"]["from"] / 1000, p["offsets"]["to"] / 1000) for p in parts if re.search("[a-zA-Z0-9]", p["text"])]


def spread_words(text, loud):
    """Give each word a share of the loud frames, by its number of letters."""
    words, frames = [w for w in text.split() if re.search("[a-zA-Z0-9]", w)], np.where(loud > .12)[0]
    if not words or not len(frames):
        sys.exit("no words in --text, or the voice file is silent")
    ends = np.cumsum([len(w) + 1 for w in words]) / sum(len(w) + 1 for w in words) * len(frames)
    starts = np.concatenate([[0], ends[:-1]])
    return [(w, float(frames[int(a)] / FPS), float((frames[min(int(b), len(frames) - 1)] + 1) / FPS)) for w, a, b in zip(words, starts, ends)]


def loudness(wav):
    with wave.open(wav) as f:
        pcm = np.frombuffer(f.readframes(f.getnframes()), np.int16).astype(float)
    n, step = int(len(pcm) / RATE * FPS) + 1, RATE / FPS
    rms = np.array([np.sqrt((np.append(pcm[int(i * step):int((i + 1) * step)], 0) ** 2).mean()) for i in range(n)])
    return rms / max(np.percentile(rms, 95), 1)


def mouths(words, loud):
    """Shapes over the word times; quiet frames get a small or closed mouth."""
    v = ["rest"] * len(loud)
    for text, a, b in words:
        s, first, last = shapes(text), int(a * FPS), max(int(b * FPS), int(a * FPS) + 2)
        for f in range(first, min(last, len(v))):
            v[f] = s[min(int((f - first) / (last - first) * len(s)), len(s) - 1)]
    fix = lambda s, k: "rest" if k < .10 else "uh" if s == "rest" or (k < .3 and s in ("ah", "oh")) else s
    return [fix(s, k) for s, k in zip(v, loud)]


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("wav")
    a.add_argument("out")
    a.add_argument("--text")
    o = a.parse_args()
    model = model_path()
    with tempfile.TemporaryDirectory() as d:
        wav = d + "/a.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", o.wav, "-ar", str(RATE), "-ac", "1", "-c:a", "pcm_s16le", wav], check=True)
        loud = loudness(wav)
        if o.text:
            words = spread_words(o.text, loud)
        elif shutil.which("whisper-cli") and model:
            words = measured_words(wav, d, model)
        else:
            sys.exit('whisper-cli or its model was not found. Install it (references/setup.md) or add --text "the spoken words"')
    Path(o.out).parent.mkdir(parents=True, exist_ok=True)
    Path(o.out).write_text(json.dumps(mouths(words, loud)))
    print("\n".join(f"{x:6.2f} {y:6.2f}  frame {int(x * FPS):3d}  {w}" for w, x, y in words))


if __name__ == "__main__":
    main()
