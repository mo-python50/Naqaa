import argparse
import os
from pathlib import Path
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

import noisereduce as nr
import soundfile as sf
from resemblyzer import VoiceEncoder

from Basi import AUDIO_FILE, PAUSE, RES_LIMIT, ECAPA_LIMIT
from prepare import make_wav
from detect1 import get_levels, loud_bits, join_bits, fix_bits
from voice import voice_prints, main_match
from ecapa import get_model, model_prints
from crowd import group_crowd, cut_out
from rebuild import quiet_spot, glue_parts


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Naqaa")
    parser.add_argument("src", nargs="?", default=AUDIO_FILE, help="Audio file")
    parser.add_argument("--gap", type=float, default=PAUSE, help="Pause in seconds (0.5 - 10)")
    args = parser.parse_args()
    if not 0.5 <= args.gap <= 10:
        parser.error("Pause must be 0.5 - 10 seconds")
    SRC, GAP = args.src, args.gap
    print(f"File: {SRC} | pause: {GAP}s\n")

    wav = make_wav(SRC)
    sound, rate = sf.read(wav, dtype="float32")
    length = len(sound) / rate

    quiet = nr.reduce_noise(y=sound, sr=rate, stationary=True)
    bits, _, _ = loud_bits(get_levels(quiet, rate), drop_db=20)
    bits = fix_bits(join_bits(bits), length)

    wins, p1 = voice_prints(sound, rate, bits, VoiceEncoder("cpu", verbose=False))
    m1 = main_match(p1)

    m2 = main_match(model_prints(sound, rate, wins, get_model()))

    low_res = m1 < RES_LIMIT
    low_ecapa = m2 < ECAPA_LIMIT
    flags = low_res | low_ecapa
    print(f"Suspect windows: Resemblyzer {low_res.sum()}, ECAPA {low_ecapa.sum()}, "
          f"both {(low_res & low_ecapa).sum()}, total {flags.sum()}")

    groups = group_crowd(wins, flags)
    print("\nRemoved audience:")
    for s, e in groups:
        print(f"  {s:7.2f} -> {e:7.2f}  ({e - s:.2f}s)")
    keep = cut_out(bits, groups)

    tone_at, _ = quiet_spot(get_levels(sound, rate))
    out_file = f"{Path(SRC).stem}_clean_{GAP}s.mp3"
    new_len = glue_parts(SRC, keep, GAP, tone_at, out_file)

    print(f"\nParts: {len(bits)} -> {len(keep)} after removing audience")
    print(f"Length: {length:.1f}s -> {new_len:.1f}s")
    print(f"Saved: {out_file}")
