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

2. DETECT (three votes, no single one trusted alone):
   a. Speech *dynamics*, not merely "not music": 5-second librosa
      windows (RMS, centroid, flatness, ZCR, quiet-subframe fraction,
      subframe-RMS CV).  Intro music -- including songs with lyrics --
      is metronomic (CV ~0.1-0.5, quiet ~0, constant peak); speech /
      ASMR is burstier (CV >=0.55 with quiet gaps, or CV >=0.9 bursts).
      A candidate needs >=3 speech-like windows in 4.  This alone kills
      the music-test trap (verse windows look "non-music" on
      flatness/centroid but have CV 0.1-0.3 and peak ~0.06).
   b. A video scene switch: decode the head at 160x90/2fps and flag
      5-second windows whose max frame-diff >=40 and mean diff is
      >=2.2x the preceding minute's median (a hard cut / fade to the
      content scene; intro illustrations are near-static).  The audio
      candidate must have such a spike within --scene-window-sec
      (default 90s -- observed lags: video first by 15s, speech first
      by 31s and by 73s, so no tighter window fits all three files).
      If NO spikes exist at all in the head, fall back to audio-only.
   c. Whisper greeting (corroboration only, never a veto): transcribe
      [candidate-20s, candidate+90s] with an ensemble (tiny + small by
      default -- no single model got all three files right: tiny nailed
      Claus, small nailed Nov/music-test, base looped on two of them).
      Repetition-loop segments are discarded; a greeting (hello/hi/hey/
      welcome/meowdy/...) counts only if it overlaps a speech-like
      window.  If no greeting is corroborated we still cut on (a)+(b).
   The accepted cut is refined to the first audible second after the
   music fade using 1-second features.

3. TRIM: stream-copy the repaired TS from the detected cut (snapping
   back to the previous keyframe, GOP is ~4.17 s -- the exact keyframe
   actually used is reported) into an MP4 with faststart.  Use
   --reencode for a frame-accurate cut at the cost of a full
   libx264 re-encode.

Requirements
------------
  * ffmpeg + ffprobe (searched in $FFMPEG/$FFPROBE, /opt/homebrew/bin,
    /usr/local/bin, then PATH)
  * Python 3.11+ with numpy + librosa + openai-whisper (scipy/torch
    come with those).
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
import re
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

def is_speech_like(w) -> bool:
    """Bursty / gappy dynamics that sustained intro music (lyrics or
    not) does not show: high subframe-RMS CV with quiet gaps between
    phrases, or very high CV bursts.  Music-test intro verses have
    CV 0.1-0.3 and quiet ~0; true speech windows have CV >=0.55."""
    return ((w["cv"] >= 0.55 and w["quiet"] >= 0.08 and w["rms"] >= 0.015)
            or (w["cv"] >= 0.9 and w["rms"] >= 0.02))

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

# ---------------------------------------------------------- scene switch --

def motion_windows(path: Path, seconds: int) -> list[dict]:
    """Per-5s frame-difference stats from a cheap 160x90 @ 2fps decode.
    Intro illustrations are near-static loops (mean diff ~2-4, max ~5);
    a cut/fade to the content scene spikes the max diff to 50-100."""
    import numpy as np
    W, H, FPS = 160, 90, 2
    cmd = [FFMPEG, "-v", "error", "-i", str(path), "-t", str(seconds),
           "-vf", f"fps={FPS},scale={W}:{H},format=gray",
           "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    prev, diffs = None, []
    try:
        while True:
            frame = proc.stdout.read(W * H)
            if len(frame) < W * H:
                break
            a = np.frombuffer(frame, dtype=np.uint8).astype(np.float32)
            if prev is not None:
                diffs.append(float(np.mean(np.abs(a - prev))))
            prev = a
    finally:
        proc.wait()
    out = []
    for start in range(0, seconds, 5):
        seg = diffs[start * FPS:(start + 5) * FPS]
        out.append({"t": start,
                    "mean": float(np.mean(seg)) if seg else 0.0,
                    "max": float(np.max(seg)) if seg else 0.0})
    return out

def find_scene_spikes(motion: list[dict]) -> list[int]:
    """Window starts whose max diff >=40 AND mean diff >=2.2x the
    preceding 12 windows' median (a real cut, not a moving avatar)."""
    import numpy as np
    spikes = []
    for i, w in enumerate(motion):
        if i < 6:
            continue
        med = float(np.median([x["mean"] for x in motion[max(0, i - 12):i]]))
        if w["max"] >= 40 and w["mean"] >= 2.2 * med:
            spikes.append(w["t"])
    return spikes

# -------------------------------------------------------------- whisper ----

_GREETING_RE = re.compile(
    r"\b(hello|hi|hey|welcome|greetings|meowdy|good\s+(morning|afternoon|evening))\b",
    re.IGNORECASE)

def _drop_loop_segments(segments):
    """Whisper's failure mode on music/silence is a repeated phrase with
    suspiciously high confidence.  Drop every segment whose normalised
    text occurs >=4 times in the clip."""
    from collections import Counter
    def norm(s):
        return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()
    counts = Counter(norm(s["text"]) for s in segments if s["text"].strip())
    return [s for s in segments
            if s["text"].strip() and counts[norm(s["text"])] < 4]

def whisper_greeting(head_wav: Path, work: Path, candidate_t: int,
                     wins: list[dict], models: list[str]) -> dict | None:
    """Transcribe [candidate-20s, candidate+90s] with each Whisper model;
    return the first greeting segment that overlaps a speech-like
    window, or None.  Corroboration only -- never gates the cut."""
    try:
        import whisper
    except ImportError:
        return None
    import os
    os.environ["PATH"] = "/opt/homebrew/bin:" + os.environ["PATH"]  # whisper calls `ffmpeg`
    start = max(0, candidate_t - 20)
    clip = work / "greet.wav"
    run([FFMPEG, "-y", "-v", "error", "-ss", str(start), "-i", str(head_wav),
         "-t", str(110), "-vn", "-ac", "1", "-ar", "16000", str(clip)])
    speech_windows = [w for w in wins if is_speech_like(w)
                      and candidate_t - 10 <= w["t"] <= candidate_t + 60]
    for model_name in models:
        try:
            print(f"  whisper[{model_name}]: checking greeting near {candidate_t}s ...")
            model = whisper.load_model(model_name)
            result = model.transcribe(str(clip), verbose=False, fp16=False,
                                      temperature=0)
            del model
        except Exception as exc:  # download failure, OOM, ... -> next model
            print(f"  whisper[{model_name}] failed ({exc}); trying next model")
            continue
        for seg in _drop_loop_segments(result["segments"]):
            t0, t1 = seg["start"] + start, seg["end"] + start
            if not (candidate_t - 20 <= t0 <= candidate_t + 60):
                continue
            if seg.get("avg_logprob", 0) < -0.7:
                continue
            if not _GREETING_RE.search(seg["text"]):
                continue
            if any(t0 < w["t"] + 5 and t1 > w["t"] for w in speech_windows):
                print(f"  whisper[{model_name}] greeting corroborated: "
                      f"{t0:.1f}s {seg['text'].strip()[:60]!r}")
                return {"model": model_name, "start_sec": t0, "text": seg["text"].strip()}
    return None

def detect_cut(wav: Path, video: Path, work: Path, search_seconds: int,
               min_intro_sec: int = 60, scene_window_sec: int = 90,
               use_whisper: bool = True,
               whisper_models: list[str] | None = None) -> dict:
    import librosa
    y, sr = librosa.load(str(wav), sr=16000, mono=True)
    wins = window_features(y, sr, 5)
    speech = [is_speech_like(w) for w in wins]
    print("  scanning video motion for scene switches ...")
    spikes = find_scene_spikes(motion_windows(video, search_seconds))
    print(f"  scene-switch spikes: {spikes if spikes else 'none'}")
    for i, w in enumerate(wins):
        if w["t"] < min_intro_sec or sum(speech[i:i + 4]) < 3:
            continue
        if spikes and not any(abs(s - w["t"]) <= scene_window_sec for s in spikes):
            print(f"  candidate {w['t']}s: speech-like but no scene switch "
                  f"within +/-{scene_window_sec}s -- rejected")
            continue
        cut = refine_cut(y, sr, max(0, w["t"] - 10), float(w["t"]))
        greeting = (whisper_greeting(wav, work, w["t"], wins, whisper_models or ["tiny", "small"])
                    if use_whisper else None)
        if not greeting:
            print("  (no Whisper greeting corroborated -- accepting on "
                  "speech dynamics + scene switch)")
        return {"cut_sec": cut, "window_start_sec": w["t"], "greeting": greeting,
                "scene_spikes": spikes}
    raise RuntimeError("No speech candidate with a nearby scene switch found "
                       "in search window -- raise --search-minutes or "
                       "lower --min-intro-sec (or --no-whisper is not the "
                       "issue: Whisper never vetoes).")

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
    ap.add_argument("--work-dir", default=None,
                    help="scratch/working directory (default: a temp dir per file; "
                         "with this flag, <work-dir>/<stem>/ is used -- still cleaned "
                         "unless --keep-work)")
    ap.add_argument("--scene-window-sec", type=int, default=90,
                    help="audio candidate must have a scene-switch spike within "
                         "this many seconds either side (default 90)")
    ap.add_argument("--no-whisper", action="store_true",
                    help="skip Whisper greeting corroboration (faster; "
                         "audio + scene switch still decide)")
    ap.add_argument("--whisper-models", default="tiny,small",
                    help="comma-separated Whisper ensemble for greeting checks "
                         "(default tiny,small -- no single model was right on all files)")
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
        if args.work_dir:
            work = Path(args.work_dir) / src.stem
            work.mkdir(parents=True, exist_ok=True)
        else:
            work = Path(tempfile.mkdtemp(prefix=f"trim_{src.stem}_"))
        print(f"  work dir: {work}")
        try:
            repaired = repair(src, work)
            wav = work / "head.wav"
            run([FFMPEG, "-y", "-v", "error", "-i", str(repaired),
                 "-t", str(args.search_minutes * 60), "-vn", "-ac", "1", "-ar", "16000",
                 str(wav)])
            det = detect_cut(wav, repaired, work,
                             search_seconds=args.search_minutes * 60,
                             min_intro_sec=args.min_intro_sec,
                             scene_window_sec=args.scene_window_sec,
                             use_whisper=not args.no_whisper,
                             whisper_models=[m.strip() for m in args.whisper_models.split(",") if m.strip()])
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
