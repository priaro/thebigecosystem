"""doctor.py   what is installed, what is missing, and what still works without it."""
import importlib.util
import os
import shutil
import sys
from pathlib import Path

folder = Path(os.environ.get("KOKORO_DIR", "~/.cache/kokoro")).expanduser()
models = [os.environ["WHISPER_MODEL"]] if os.environ.get("WHISPER_MODEL") else ["~/.cache/whisper/ggml-small.en.bin"]
have = lambda m: importlib.util.find_spec(m) is not None
need = [("python 3.10+", sys.version_info >= (3, 10), "install a newer Python"),
        ("ffmpeg, ffprobe", bool(shutil.which("ffmpeg") and shutil.which("ffprobe")), "brew install ffmpeg / apt install ffmpeg"),
        ("opencv, numpy, pillow", all(map(have, ("cv2", "numpy", "PIL"))), "pip install -r requirements.txt")]
extra = [("kokoro voice", have("kokoro_onnx") and have("soundfile") and (folder / "kokoro-v1.0.onnx").exists() and (folder / "voices-v1.0.bin").exists(), "or use any WAV file as the voice"),
         ("whisper word times", bool(shutil.which("whisper-cli")) and any(Path(m).expanduser().exists() for m in models), 'or use lips.py --text "the words"'),
         ("OPENROUTER_API_KEY", bool(os.environ.get("OPENROUTER_API_KEY")), "only for openrouter.py; any other image tool is fine")]
for title, rows in (("NEEDED", need), ("OPTIONAL", extra)):
    print(title)
    for name, ok, tip in rows:
        print(f"  {'ok     ' if ok else 'missing'} {name}" + ("" if ok else f"   -> {tip}"))
sys.exit(0 if all(r[1] for r in need) else 1)
