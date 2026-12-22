import os
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

import numpy as np
import noisereduce as nr
import soundfile as sf
from resemblyzer import VoiceEncoder

from prepare import make_wav
from detect1 import get_levels, loud_bits, join_bits, fix_bits
from voice import voice_prints, main_match
from ecapa import get_model, model_prints

CROWD = [(27.5, 31.5), (46.7, 51.7), (84.1, 85.1), (108.4, 109.4), (291.2, 293.8)]


def is_marked(s, e):
    return any(s >= cs - 1e-6 and e <= ce + 1e-6 for cs, ce in CROWD)


def show_result(name, wins, match):
    marked = np.array([is_marked(s, e) for s, e in wins])
    c, r = match[marked], match[~marked]
    sep = (np.median(r) - c.mean()) / r.std()
    print(f"\n=== {name} ===")
    print(f"Other windows (median): {np.median(r):.3f}")
    print(f"Audience windows (mean): {c.mean():.3f}")
    print(f"Separation: {sep:.2f} (higher is better)")
    lowest = np.argsort(match)[:15]
    hits = sum(marked[i] for i in lowest)
    print(f"Lowest 15: {hits} in marked audience")
    return sep


if __name__ == "__main__":
    wav = make_wav("sample.mp3")
    sound, rate = sf.read(wav, dtype="float32")
    quiet = nr.reduce_noise(y=sound, sr=rate, stationary=True)
    bits, _, _ = loud_bits(get_levels(quiet, rate), drop_db=20)
    bits = fix_bits(join_bits(bits), len(sound) / rate)

    wins, p1 = voice_prints(sound, rate, bits, VoiceEncoder("cpu", verbose=False))
    m1 = main_match(p1)
    show_result("Resemblyzer", wins, m1)

    p2 = model_prints(sound, rate, wins, get_model())
    m2 = main_match(p2)
    show_result("ECAPA", wins, m2)

    np.save("sim_ecapa.npy", m2)
    print("\nLowest 15 (ECAPA):")
    for i in sorted(np.argsort(m2)[:15]):
        s, e = wins[i]
        mark = "  <- audience" if is_marked(s, e) else ""
        print(f"  {s:7.1f} -> {e:7.1f}   ECAPA {m2[i]:.3f}   Resemblyzer {m1[i]:.3f}{mark}")
