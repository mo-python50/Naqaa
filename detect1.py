import numpy as np
from prepare import make_wav
import soundfile as sf
import noisereduce as nr
from Basi import AUDIO_FILE
# static
STEP = 0.05

def get_levels(sound, rate):
    n = int(rate*STEP)
    frames = sound[:len(sound) // n * n].reshape(-1, n)
    rms  = np.sqrt((frames** 2).mean(axis=1))
    return 20 * np.log10(rms + 1e-10)

def loud_bits(levels, drop_db=14):
    top = np.percentile(levels[levels > -100], 90)
    limit = top - drop_db
    on = levels > limit

    bits, begin = [], None
    for i, a in enumerate(np.append(on, False)):
        if a and begin is None:
            begin = i
        elif not a and begin is not None:
            bits.append([begin * STEP, i * STEP])
            begin = None
    return bits, top, limit

def join_bits(bits, min_gap=0.4):
    joined = []
    for s, e in bits:
        if joined and s - joined[-1][1] < min_gap:
            joined[-1][1] = e
        else:
            joined.append([s, e])
    return joined

def fix_bits(bits, length, min_len=0.3, pad=0.15):
    good = []
    for s, e in bits:
        if e - s < min_len:
            continue
        s = max(0, s - pad)
        e = min(length, e + pad)
        good.append([round(s, 2), round(e, 2)])
    return good
if __name__ == "__main__":
    wav = make_wav("sample3.mp3")
    sound, rate = sf.read(wav, dtype="float32")
    print("Samples:", len(sound))
    print("Seconds:", round(len(sound) / rate, 1))
    quiet = nr.reduce_noise(y=sound, sr=rate, stationary=True)
    levels = get_levels(quiet, rate)
    ...
    bits, top, limit = loud_bits(levels, drop_db=20)
    bits, top, limit = loud_bits(levels)
    print(f"Reciter level: {top:.1f} dB")
    print(f"Limit: {limit:.1f} dB")
    print(f"Parts before merge: {len(bits)}")

    joined = join_bits(bits)
    print(f"Parts after merge: {len(joined)}")
    length = len(sound) / rate
    good = fix_bits(joined, length)
    print(f"Final parts: {len(good)}")
    for i, (s, e) in enumerate(good, 1):
        gap = s - good[i - 2][1] if i > 1 else 0
        print(f"{i:>3}. {s:7.2f} -> {e:7.2f}  len {e - s:6.2f}  gap {gap:6.2f}")

    total = sum(e - s for s, e in good)
    print(f"\nRecitation: {total:.1f}s of {length:.1f}s")
