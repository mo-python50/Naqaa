import numpy as np
import soundfile as sf

import settings
from naqaa.audio import to_wav16k
from naqaa.clean import find_recitation
from naqaa.detect import clean_parts, ecapa_prints, find_parts, frame_db, load_ecapa, merge_parts, reciter_similarity, resemblyzer_prints

TEST = "loudness"
CROWD = [(27.5, 31.5), (46.7, 51.7), (84.1, 85.1), (108.4, 109.4), (291.2, 293.8), (2.5, 3.5), (32.0, 33.5), (64.7, 65.7), (294.8, 296.2)]


def loudness_demo(path):
    audio, sr = sf.read(to_wav16k(path), dtype="float32")
    duration = len(audio) / sr
    parts, loud, limit = find_parts(frame_db(audio, sr))
    merged = merge_parts(parts)
    final = clean_parts(merged, duration)
    print(f"Length: {duration:.1f}s | reciter {loud:.1f} dB | limit {limit:.1f} dB")
    print(f"Parts: {len(parts)} -> merged {len(merged)} -> clean {len(final)}")
    for i, (s, e) in enumerate(final, 1):
        gap = s - final[i - 2][1] if i > 1 else 0
        print(f"{i:>3}. {s:7.2f} -> {e:7.2f}  len {e - s:6.2f}  gap {gap:6.2f}")


def report(name, windows, sim):
    crowd = np.array([any(s >= cs - 1e-6 and e <= ce + 1e-6 for cs, ce in CROWD) for s, e in windows])
    others = sim[~crowd]
    strength = (np.median(others) - sim[crowd].mean()) / others.std()
    hits = sum(crowd[i] for i in np.argsort(sim)[:15])
    print(f"{name:12s} separation {strength:.2f} | lowest 15: {hits} audience")


def compare_models(path="sample.mp3"):
    audio, sr = sf.read(to_wav16k(path), dtype="float32")
    windows, prints = resemblyzer_prints(audio, sr, find_recitation(audio, sr))
    report("Resemblyzer", windows, reciter_similarity(prints))
    report("ECAPA", windows, reciter_similarity(ecapa_prints(audio, sr, windows, load_ecapa())))


if TEST == "loudness":
    loudness_demo(settings.INPUT_FILE)
else:
    compare_models()
