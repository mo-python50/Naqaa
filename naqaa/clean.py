import json
import os
import time
from pathlib import Path

import soundfile as sf

from .audio import compose, load_audio, quiet_second, rebuild, save_audio, save_video, to_mono16k, to_wav16k
from .detect import FRAME_S, Tuning, analyze, classic_crowd_spans, clean_parts, ecapa_prints, find_parts, frame_db, load_ecapa, merge_parts, reciter_similarity, resemblyzer_prints, segment


AUDIO_EXT = (".mp3", ".wav", ".flac", ".m4a", ".ogg", ".opus")


def subtract(ranges, holes, min_len=0.02):
    out = []
    for a, b in ranges:
        pieces = [[a, b]]
        for h0, h1, *_ in holes:
            remaining = []
            for c0, c1 in pieces:
                if h1 <= c0 or h0 >= c1:
                    remaining.append([c0, c1])
                    continue
                if h0 > c0:
                    remaining.append([c0, h0])
                if h1 < c1:
                    remaining.append([h1, c1])
            pieces = remaining
        out += [p for p in pieces if p[1] - p[0] > min_len]
    return out


def merge_close(ranges, gap=0.3):
    merged = []
    for a, b in ranges:
        if merged and a - merged[-1][1] < gap:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return merged


def output_name(path, video=False):
    base, ext = os.path.splitext(path)
    if video:
        return base + "_final.mp4"
    return base + "_final" + (ext if ext.lower() in AUDIO_EXT else ".mp3")


def clean_file(path, out=None, cfg=None, log=print, progress=None, video=False, decisions_path=None):
    cfg = (cfg or Tuning()).validate()
    report = progress or (lambda f: None)
    started = time.time()
    out = out or output_name(path, video)

    log(f"File: {os.path.basename(path)}")
    log("1) Reading audio")
    audio, sr, info = load_audio(path)
    duration = len(audio) / sr
    log(f"   Length: {duration / 60:.1f} min | {sr} Hz | {audio.shape[1]} ch")
    audio16 = to_mono16k(audio, sr)
    report(0.03)

    log("2) Analyzing")
    ev = analyze(audio16, use_sound_type=cfg.use_sound_type, log=log, progress=lambda f: report(0.03 + 0.8 * f))
    keep, audience = segment(ev, cfg)
    report(0.86)

    log("3) Building the output")
    result, groups, timeline = compose(audio, sr, ev, keep, audience, cfg, log=log)
    if not groups:
        log("   No recitation found. Saving the file as is.")
        result, groups, timeline = audio, [[0.0, duration]], [("orig", 0.0, duration)]
    report(0.92)
    if video and info.get("has_video"):
        save_video(path, out, timeline, result, sr, log=log)
    else:
        save_audio(result, sr, out, bitrate=info.get("bitrate"))
    report(1.0)

    removed = subtract(merge_close(audience), groups)
    decisions = {"input": os.path.basename(path), "output": os.path.basename(out), "pause_seconds": cfg.pause, "input_duration": round(duration, 3), "output_duration": round(len(result) / sr, 3), "kept": [[round(a, 3), round(b, 3)] for a, b in groups], "removed_audience": [[round(a, 3), round(b, 3)] for a, b in removed]}
    log(f"   Kept: {sum(b - a for a, b in groups):.1f}s in {len(groups)} parts")
    log(f"   Audience removed: {sum(b - a for a, b in removed):.1f}s")
    log(f"   Output: {len(result) / sr / 60:.2f} min (was {duration / 60:.2f})")
    with open(decisions_path or os.path.splitext(out)[0] + "_decisions.json", "w", encoding="utf-8") as f:
        json.dump(decisions, f, ensure_ascii=False, indent=1)
    log(f"Done in {time.time() - started:.0f}s | {out}")
    decisions["_evidence"] = ev
    return decisions


def find_recitation(audio, sr):
    import noisereduce as nr
    quiet_copy = nr.reduce_noise(y=audio, sr=sr, stationary=True)
    parts, _, _ = find_parts(frame_db(quiet_copy, sr), drop_db=20)
    return clean_parts(merge_parts(parts), len(audio) / sr)


def clean_file_classic(path, out=None, gap_s=1.0, resemblyzer_limit=0.70, ecapa_limit=0.17, use_ecapa=True, log=print):
    path = Path(path)
    out = Path(out) if out else path.with_name(f"{path.stem}_final_classic.mp3")
    log(f"File: {path.name} | pause: {gap_s}s | method: classic")
    audio, sr = sf.read(to_wav16k(path), dtype="float32")
    duration = len(audio) / sr

    log("1) Finding the recitation")
    parts = find_recitation(audio, sr)

    log("2) Checking voice prints")
    windows, prints = resemblyzer_prints(audio, sr, parts)
    is_crowd = reciter_similarity(prints) < resemblyzer_limit
    if use_ecapa:
        try:
            is_crowd |= reciter_similarity(ecapa_prints(audio, sr, windows, load_ecapa())) < ecapa_limit
        except Exception as ex:
            log(f"   ECAPA failed, skipping it: {type(ex).__name__}")

    crowd = classic_crowd_spans(windows, is_crowd)
    for s, e in crowd:
        log(f"   Audience: {s:7.2f} -> {e:7.2f}")
    reciter_parts = subtract(parts, crowd, min_len=0.3)

    log("3) Building the output")
    tone_start, _ = quiet_second(frame_db(audio, sr), FRAME_S)
    new_duration = rebuild(path, reciter_parts, gap_s, tone_start, out)
    decisions = {"input": path.name, "output": out.name, "pause_seconds": gap_s, "input_duration": round(duration, 3), "output_duration": round(new_duration, 3), "kept": reciter_parts, "removed_audience": crowd}
    with open(out.with_name(out.stem + "_decisions.json"), "w", encoding="utf-8") as f:
        json.dump(decisions, f, ensure_ascii=False, indent=1)
    log(f"Done: {duration:.1f}s -> {new_duration:.1f}s | {out}")
    return decisions


def export_clips(src, spans, folder="suspects", context=1.0):
    from pydub import AudioSegment
    audio = AudioSegment.from_file(str(src))
    out = Path(folder)
    out.mkdir(exist_ok=True)
    names = []
    for n, (s, e, *_) in enumerate(spans, 1):
        a, b = max(0, s - context), e + context
        name = out / f"{n:02d}_{s:.1f}-{e:.1f}.mp3"
        audio[int(a * 1000):int(b * 1000)].export(name, format="mp3")
        names.append(name)
    return names


def export_removed(src, decisions_path, folder=None):
    with open(decisions_path, encoding="utf-8") as f:
        removed = json.load(f)["removed_audience"]
    folder = folder or Path(src).with_name(Path(src).stem + "_review")
    return export_clips(src, removed, folder)
