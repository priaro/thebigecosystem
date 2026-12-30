"""check.py VIDEO [--min 10 --max 15]   the technical check: size, frame rate, codecs, length, loudness, dead silence."""
import argparse
import json
import re
import subprocess
import sys

a = argparse.ArgumentParser(description=__doc__)
a.add_argument("video")
a.add_argument("--min", type=float, default=0)
a.add_argument("--max", type=float, default=600)
o = a.parse_args()
info = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", o.video], check=True, capture_output=True, text=True).stdout)
v = next((s for s in info["streams"] if s["codec_type"] == "video"), {})
s = next((s for s in info["streams"] if s["codec_type"] == "audio"), {})
d, rows = float(info["format"]["duration"]), []
rows.append(("picture", f"{v.get('width')}x{v.get('height')} {v.get('r_frame_rate')} {v.get('codec_name')} {v.get('pix_fmt')}",
             (v.get("width"), v.get("height"), v.get("r_frame_rate"), v.get("codec_name"), v.get("pix_fmt")) == (1920, 1080, "24/1", "h264", "yuv420p")))
rows.append(("length", f"{d:.2f} s", o.min <= d <= o.max))
seen = int(v.get("nb_frames") or 0)
rows.append(("frames", f"{seen} for {d:.2f} s (a broken render has fewer)", abs(seen / 24 - d) < .15))
rows.append(("sound", s.get("codec_name", "none"), s.get("codec_name") == "aac"))
if s:
    log = subprocess.run(["ffmpeg", "-nostats", "-i", o.video, "-af", "ebur128=peak=true,silencedetect=n=-70dB:d=0.25", "-f", "null", "-"], capture_output=True, text=True, errors="replace").stderr
    loud, peak = re.findall(r"I:\s+(-?[\d.]+|-inf) LUFS", log), re.findall(r"Peak:\s+(-?[\d.]+|-inf) dBFS", log)
    loud, peak, dead = float(loud[-1]), float(peak[-1]), re.findall(r"silence_start: (-?[\d.]+)", log)
    rows += [("loudness", f"{loud} LUFS (goal -14 to -17)", -17.5 <= loud <= -13.5), ("true peak", f"{peak} dB (goal under -1)", peak < -1),
             ("dead silence", f"at {', '.join(dead)} s" if dead else "none", not dead)]
for name, value, ok in rows:
    print(f"{'ok  ' if ok else 'FAIL'} {name:13s} {value}")
sys.exit(0 if all(r[2] for r in rows) else 1)
