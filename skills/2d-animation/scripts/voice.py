"""voice.py OUT.wav VOICE SPEED "text"   free local voice (Kokoro), 48 kHz mono.
Any other voice works too: save it as a WAV and skip this script.
Needs: pip install kokoro-onnx soundfile, and two model files in ~/.cache/kokoro (or KOKORO_DIR). See references/setup.md."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def main():
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    out, voice, speed, text = sys.argv[1:]
    folder = Path(os.environ.get("KOKORO_DIR", "~/.cache/kokoro")).expanduser()
    model, voices = folder / "kokoro-v1.0.onnx", folder / "voices-v1.0.bin"
    missing = [str(p) for p in (model, voices) if not p.exists()]
    if missing:
        sys.exit(f"Voice model files are missing: {missing}. See references/setup.md")
    try:
        import soundfile
        from kokoro_onnx import Kokoro
    except ImportError as e:
        sys.exit(f"{e}. Run: pip install kokoro-onnx soundfile")
    audio, rate = Kokoro(str(model), str(voices)).create(text, voice=voice, speed=float(speed), lang="en-us")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as d:
        soundfile.write(d + "/a.wav", audio, rate)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", d + "/a.wav", "-ar", "48000", out], check=True)
    print(out, round(len(audio) / rate, 2), "s")


if __name__ == "__main__":
    main()
