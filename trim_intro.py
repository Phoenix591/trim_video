#!/Users/kyle/video-trim-venv/bin/python
"""
trim_intro.py -- repair, detect the intro end, and trim ASMR
recordings to an MP4 starting at the real content.

Pipeline
--------
1. REPAIR (generalised): some recordings are several MPEG-TS chunks
   concatenated byte-for-byte (e.g. a DVR download re-joined after a drop).
   Each chunk restarts its PTS at ~64.17s, so ffprobe reports only the
   LAST chunk's duration and players stutter at the seams.  We detect
   every PTS reset by scanning ffprobe packet timestamps, split the file
   at the corresponding byte offsets (PAT packets), re-stamp each chunk
   with `-reset_timestamps` + a cumulative `-output_ts_offset`, and
   re-concatenate.  A single-chunk file just gets a normalising remux
   (timestamps reset to 0, timed-ID3 data stream dropped).
   Nothing is dropped or re-encoded during repair: stream copy only.

2. DETECT: extract the first --search-minutes of mono 16 kHz audio and
   score 5-second windows with librosa features (RMS, spectral centroid,
   spectral flatness, zero-crossing rate, quiet-subframe fraction and
   RMS coefficient of variation).  The pre-stream music is steady, tonal
   and unbroken (low flatness/centroid, quiet ~= 0, low CV); speech / ASMR
   is burstier, higher-centroid, noisier and gappier.  A cut is accepted
   only after the first sustained non-music run (>=9 of next 12 windows
   non-music, no >=4-window music run in the next 120 s), then refined
   to the first audible second after the music fade using 1-second
   features.  No Whisper / ML model is needed (Whisper 'tiny' happily
   hallucinates rap lyrics over the Nov music, so it is NOT trusted
   here -- it was only used once, manually, to sanity-check the
   spectral detector).

3. TRIM: stream-copy the repaired TS from the detected cut (snapping
   back to the previous keyframe, GOP is ~4.17 s -- the exact keyframe
   actually used is reported) into an MP4 with faststart.  Use
   --reencode for a frame-accurate cut at the cost of a full
   libx264 re-encode.

Requirements
------------
  * ffmpeg + ffprobe (searched in $FFMPEG/$FFPROBE, /opt/homebrew/bin,
    /usr/local/bin, then PATH)
  * Python 3.11+ with numpy + librosa (scipy comes with librosa).
    Recommended:  ~/video-trim-venv  (Homebrew Python 3.15 -- verified
    to have cp315 wheels for numpy 2.5.5 / scipy 1.18.1 / librosa 1.1.0),
    with this script living in ~/video-trim-venv/trim-intro/:

      /opt/homebrew/bin/python3 -m venv ~/video-trim-venv
      ~/video-trim-venv/bin/pip install -e ~/video-trim-venv/trim-intro

Usage (via the ~/.local/bin/trim_intro symlink, or directly):
-----
  trim_intro file1.ts file2.ts
  trim_intro --dry-run file.ts    # detect only
  trim_intro --reencode file.ts   # frame-accurate
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# ---------------------------------------------------------------- tooling --

def find_tool(name: str) -> str:
    for env in (f"{name.upper()}",):
        if os.environ.get(env):
            return os.environ[env]
    for cand in (f"/opt/homebrew/bin/{name}", f"/usr/local/bin/{name}"):
        if os.path.exists(cand) and os.access(cand, os.X_OK):
            return cand
    found = shutil.which(name)
    if found:
        return found
    sys.exit(f"ERROR: {name} not found. Install ffmpeg (e.g. `brew install ffmpeg`); "
             "or set FFMPEG=/path/to/ffmpeg and FFPROBE=/path/to/ffprobe.")

FFMPEG = find_tool("ffmpeg")
FFPROBE = find_tool("ffprobe")

def run(cmd, **kw):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    return subprocess.run(cmd, check=True, **kw)

def probe_format(path: Path) -> dict:
    out = subprocess.run(
        [FFPROBE, "-v", "error", "-show_format", "-show_entries",
         "format=duration,start_time,size,bit_rate", "-of", "json", str(path)],
        check=True, capture_output=True, text=True).stdout
    return json.loads(out)["format"]

def probe_streams(path: Path) -> list[dict]:
    out = subprocess.run(
        [FFPROBE, "-v", "error", "-show_entries",
         "stream=index,codec_type,codec_name,duration,start_time",
         "-of", "json", str(path)],
        check=True, capture_output=True, text=True).stdout
    return json.loads(out)["streams"]

def scan_packets(path: Path, stream: str):
    """Yield (pts, pos, flags) for a video:0 / audio:0 stream, streaming
    ffprobe's CSV so multi-GB files never need to be held in memory."""
    cmd = [FFPROBE, "-v", "error", "-select_streams", stream,
           "-show_entries", "packet=pts_time,pos,flags", "-of", "csv=p=0", str(path)]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, bufsize=1)
    for line in proc.stdout:
        parts = line.strip().split(",")
        if len(parts) < 3 or parts[0] in ("N/A", ""):
            continue
        try:
            yield float(parts[0]), int(parts[1]), parts[2]
        except ValueError:
            continue
    proc.wait()
    if proc.returncode != 0:
        sys.exit(f"ffprobe packet scan failed for {stream} in {path}")

def find_pts_resets(path: Path, drop_sec: float = 1.0) -> list[dict]:
    """A chunk boundary = PTS jumps *backwards* by > drop_sec.
    Forward gaps (e.g. a 2.8 s hole inside a chunk) are NOT splits --
    the audio is continuous there and splitting would close the gap."""
    resets = []
    for stream in ("v:0", "a:0"):
        prev = None
        for idx, (pts, pos, flags) in enumerate(scan_packets(path, stream)):
            if prev is not None and pts < prev[0] - drop_sec:
                resets.append({"stream": stream, "packet_index": idx,
                               "prev_pts": prev[0], "pts": pts, "pos": pos})
            prev = (pts, pos)
    # De-duplicate: the same seam seen once per stream, keep the earliest
    # byte offset (the PAT/PMT header belongs to the new chunk).
    resets.sort(key=lambda r: r["pos"])
    merged: list[dict] = []
    for r in resets:
        if merged and r["pos"] - merged[-1]["pos"] < 188 * 64:
            merged[-1]["pos"] = min(merged[-1]["pos"], r["pos"])
            merged[-1].setdefault("streams", []).append(r["stream"])
        else:
            merged.append(dict(r))
    return merged

def align_ts_offset(path: Path, pos: int) -> int:
    """Round a ffprobe `pos` down to a 188-byte TS packet boundary that
    actually starts with the 0x47 sync byte (searching a little backwards
    in case the offset lands mid-packet on some encoders)."""
    off = (pos // 188) * 188
    with open(path, "rb") as fh:
        for _ in range(16):
            if off < 0:
                break
            fh.seek(off)
            if fh.read(1) == b"\x47":
                return off
            off -= 188
    return (pos // 188) * 188  # best effort; ffmpeg will complain loudly if wrong

def split_at(path: Path, offsets: list[int], out_dir: Path) -> list[Path]:
    starts = [0] + offsets
    ends = offsets + [path.stat().st_size]
    chunks = []
    with open(path, "rb") as fin:
        for i, (s, e) in enumerate(zip(starts, ends), 1):
            dst = out_dir / f"chunk{i}.ts"
            fin.seek(s)
            remaining = e - s
            with open(dst, "wb") as fout:
                while remaining > 0:
                    block = fin.read(min(1 << 22, remaining))
                    if not block:
                        break
                    fout.write(block)
                    remaining -= len(block)
            print(f"  chunk{i}: bytes {s}..{e} ({(e-s)/1e9:.3f} GB)")
            chunks.append(dst)
    return chunks

def remux_chunk(src: Path, dst: Path, offset: float) -> float:
    """Stream-copy one chunk, timestamps zeroed then shifted by `offset`.
    Returns the *actual* duration of the re-stamped chunk (probed), so
    the next chunk's offset is exact."""
    run([FFMPEG, "-y", "-v", "error", "-i", str(src),
         "-map", "0:v:0", "-map", "0:a:0", "-c", "copy",
         "-reset_timestamps", "1", "-output_ts_offset", f"{offset:.6f}",
         "-avoid_negative_ts", "make_zero", str(dst)])
    return float(probe_format(dst)["duration"])

def repair(path: Path, work: Path) -> Path:
    """Return a TS with monotonic timestamps starting at 0 (work dir)."""
    resets = find_pts_resets(path)
    if not resets:
        print(f"[{path.name}] no PTS resets -- single clean chunk; normalising remux only")
        dst = work / f"{path.stem}_repaired.ts"
        run([FFMPEG, "-y", "-v", "error", "-i", str(path),
             "-map", "0:v:0", "-map", "0:a:0", "-c", "copy",
             "-reset_timestamps", "1", "-avoid_negative_ts", "make_zero", str(dst)])
        return dst
    print(f"[{path.name}] {len(resets)} PTS reset(s) -- concatenated chunks:")
    for r in resets:
        print(f"    pts {r['prev_pts']:.3f} -> {r['pts']:.3f} at byte {r['pos']}")
    offsets = [align_ts_offset(path, r["pos"]) for r in resets]
    chunks = split_at(path, offsets, work)
    fixed, cumulative = [], 0.0
    for i, chunk in enumerate(chunks, 1):
        dst = work / f"chunk{i}_fixed.ts"
        dur = remux_chunk(chunk, dst, cumulative)
        print(f"  re-stamped chunk{i} @ offset {cumulative:.3f}s, duration {dur:.3f}s")
        fixed.append(dst)
        cumulative += dur
    lst = work / "concat.txt"
    lst.write_text("".join(f"file '{p.resolve()}'\n" for p in fixed))
    dst = work / f"{path.stem}_repaired.ts"
    run([FFMPEG, "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
         "-map", "0:v:0", "-map", "0:a:0", "-c", "copy",
         "-avoid_negative_ts", "make_zero", str(dst)])
    print(f"  repaired duration: {probe_format(dst)['duration']} s "
          f"(ffprobe originally reported {probe_format(path).get('duration')})")
    return dst

# ------------------------------------------------------------- detection ---

def window_features(y, sr, win_sec=5):
    """5-second windows: RMS, peak, spectral centroid / flatness,
    zero-crossing rate, quiet-subframe fraction, subframe-RMS CV."""
    import librosa, numpy as np
    out = []
    for start in range(0, len(y) // (sr * win_sec)):
        seg = y[start * sr * win_sec:(start + 1) * sr * win_sec]
        sub = np.array([np.sqrt(np.mean(seg[j:j + 1600] ** 2))
                        for j in range(0, len(seg) - 1600, 1600)])
        out.append({
            "t": start * win_sec, "rms": float(np.sqrt(np.mean(seg ** 2))),
            "peak": float(np.max(np.abs(seg))),
            "cent": float(librosa.feature.spectral_centroid(y=seg, sr=sr)[0].mean()),
            "flat": float(librosa.feature.spectral_flatness(y=seg)[0].mean()),
            "zcr": float(np.mean(librosa.feature.zero_crossing_rate(seg))),
            "quiet": float(np.mean(sub < 0.008)),
            "cv": float(np.std(sub) / np.mean(sub)) if np.mean(sub) > 0 else 0.0,
        })
    return out

def is_music(w) -> bool:
    """Steady, tonal, unbroken: the pre-stream music signature seen in
    both test files (flatness <=0.03, centroid <=~1600, quiet ~0, CV ~0.3-0.5)."""
    return (w["rms"] >= 0.015 and w["flat"] <= 0.035 and w["cent"] <= 1700
            and w["quiet"] <= 0.15 and w["cv"] <= 0.55)

def _second_features(y, sr, s):
    import librosa, numpy as np
    seg = y[s * sr:(s + 1) * sr]
    sub = np.array([np.sqrt(np.mean(seg[j:j + 1600] ** 2))
                    for j in range(0, len(seg) - 1600, 1600)])
    return {"rms": float(np.sqrt(np.mean(seg ** 2))),
            "flat": float(librosa.feature.spectral_flatness(y=seg)[0].mean()),
            "cent": float(librosa.feature.spectral_centroid(y=seg, sr=sr)[0].mean()),
            "quiet": float(np.mean(sub < 0.008))}

def _strong_music(s) -> bool:
    return s["rms"] >= 0.015 and s["flat"] <= 0.03 and s["cent"] <= 1700 and s["quiet"] <= 0.10

def refine_cut(y, sr, search_start: int, fallback: float) -> float:
    """Walk 1-second features from just before the candidate window and
    return the first audible, non-music second that is separated from
    the last strong-music second by >=2 s (fade/silence gap) and is
    followed by a sustained burst (>=3 of next 5 seconds audible)."""
    import numpy as np
    feats = [_second_features(y, sr, s)
             for s in range(search_start, min(len(y) // sr, search_start + 180))]
    last_strong = -99
    for i, f in enumerate(feats):
        if _strong_music(f):
            last_strong = i
            continue
        if f["rms"] < 0.015 or search_start + i - (search_start + last_strong) < 2:
            continue
        nxt = feats[i + 1:i + 6]
        if nxt and sum(1 for x in nxt if x["rms"] >= 0.015) >= 3:
            return float(search_start + i)
    return fallback

def detect_cut(wav: Path, min_intro_sec: int = 60) -> dict:
    import librosa
    y, sr = librosa.load(str(wav), sr=16000, mono=True)
    wins = window_features(y, sr, 5)
    music = [is_music(w) for w in wins]
    for i, w in enumerate(wins):
        if w["t"] < min_intro_sec or music[i]:
            continue
        look60 = music[i:i + 12]          # next 60 s
        if len(look60) < 12 or sum(not m for m in look60) < 9:
            continue                       # isolated music pause -- not content yet
        run, bad = 0, False                # music must not return for >=20 s in next 120 s
        for m in music[i:i + 24]:
            run = run + 1 if m else 0
            if run >= 4:
                bad = True
                break
        if bad:
            continue
        cut = refine_cut(y, sr, max(0, w["t"] - 10), float(w["t"]))
        return {"cut_sec": cut, "window_start_sec": w["t"], "windows": wins,
                "music_flags": music}
    raise RuntimeError("No sustained speech/ASMR onset found in search window "
                       "-- raise --search-minutes or lower --min-intro-sec.")

# ----------------------------------------------------------------- trim ---

def last_keyframe_at_or_before(path: Path, t: float) -> float | None:
    best = None
    for pts, _pos, flags in scan_packets(path, "v:0"):
        if pts > t:
            break
        if flags.startswith("K"):
            best = pts
    return best

def trim(repaired: Path, cut: float, out: Path, reencode: bool):
    if reencode:
        run([FFMPEG, "-y", "-v", "error", "-ss", f"{cut:.3f}", "-i", str(repaired),
             "-map", "0:v:0", "-map", "0:a:0", "-c:v", "libx264", "-preset", "medium",
             "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
             "-movflags", "+faststart", "-avoid_negative_ts", "make_zero", str(out)])
        actual = cut
    else:
        run([FFMPEG, "-y", "-v", "error", "-ss", f"{cut:.3f}", "-i", str(repaired),
             "-map", "0:v:0", "-map", "0:a:0", "-c", "copy",
             "-movflags", "+faststart", "-avoid_negative_ts", "make_zero", str(out)])
        actual = last_keyframe_at_or_before(repaired, cut)
        if actual is not None and cut - actual > 0.001:
            print(f"  note: stream-copy snapped back to keyframe at {actual:.3f}s "
                  f"({cut - actual:.2f}s before requested cut) -- use --reencode for frame accuracy")
    return actual

# ------------------------------------------------------------------- main --

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[2])
    ap.add_argument("inputs", nargs="+", help="input .ts files")
    ap.add_argument("--output-dir", default=None,
                    help="default: same directory as each input")
    ap.add_argument("--suffix", default="_trimmed",
                    help="output suffix before .mp4 (default _trimmed)")
    ap.add_argument("--search-minutes", type=int, default=30,
                    help="only scan this much audio for the onset (default 30)")
    ap.add_argument("--min-intro-sec", type=int, default=60,
                    help="ignore onsets before this (default 60)")
    ap.add_argument("--pad", type=float, default=1.0,
                    help="seconds of lead-in to keep before the detected onset (default 1)")
    ap.add_argument("--reencode", action="store_true",
                    help="frame-accurate cut via libx264 re-encode (slow, vs keyframe snap)")
    ap.add_argument("--dry-run", action="store_true",
                    help="repair + detect only; do not write the MP4")
    ap.add_argument("--keep-work", action="store_true",
                    help="keep repair / audio scratch files")
    args = ap.parse_args()
    try:
        import librosa  # noqa: F401
    except ImportError:
        sys.exit("librosa not importable. Install it into the venv:\n"
                 "  ~/video-trim-venv/bin/pip install -e ~/video-trim-venv/trim-intro")

    for raw in args.inputs:
        src = Path(raw)
        if not src.exists():
            sys.exit(f"not found: {src}")
        out_dir = Path(args.output_dir) if args.output_dir else src.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / f"{src.stem}{args.suffix}.mp4"
        print(f"\n=== {src} ===")
        work = Path(tempfile.mkdtemp(prefix=f"trim_{src.stem}_"))
        print(f"  work dir: {work}")
        try:
            repaired = repair(src, work)
            wav = work / "head.wav"
            run([FFMPEG, "-y", "-v", "error", "-i", str(repaired),
                 "-t", str(args.search_minutes * 60), "-vn", "-ac", "1", "-ar", "16000",
                 str(wav)])
            det = detect_cut(wav, min_intro_sec=args.min_intro_sec)
            cut = max(0.0, det["cut_sec"] - args.pad)
            print(f"  DETECTED onset {det['cut_sec']:.1f}s "
                  f"(5s-window trigger {det['window_start_sec']:.0f}s) -> cut at {cut:.3f}s")
            if not args.dry_run:
                trim(repaired, cut, out, args.reencode)
                print(f"  WROTE {out}  duration {probe_format(out).get('duration')}s")
            else:
                print("  --dry-run: skipping MP4")
        finally:
            if not args.keep_work:
                shutil.rmtree(work, ignore_errors=True)

if __name__ == "__main__":
    main()
