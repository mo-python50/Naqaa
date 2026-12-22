import noisereduce as nr
import soundfile as sf
from pydub import AudioSegment

from prepare import make_wav
from detect1 import STEP, get_levels, loud_bits, join_bits, fix_bits


def quiet_spot(levels, length_s=1.0):
    win = int(length_s / STEP)
    low, spot = None, None
    for i in range(len(levels) - win):
        w = levels[i:i + win]
        if (w <= -100).any():
            continue
        level = w.mean()
        if low is None or level < low:
            low, spot = level, i
    return spot * STEP, low


def build_pause(tone, pause_ms):
    pause = tone
    while len(pause) < pause_ms:
        pause = pause.append(tone, crossfade=50)
    return pause[:pause_ms]


def glue_parts(src, bits, pause_s, tone_at, out_file, xfade=40):
    sound = AudioSegment.from_file(src)
    tone = sound[int(tone_at * 1000):int((tone_at + 1.0) * 1000)]
    pause = build_pause(tone, int(pause_s * 1000))

    out = None
    for s, e in bits:
        piece = sound[int(s * 1000):int(e * 1000)]
        if out is None:
            out = piece
        else:
            out = out.append(pause, crossfade=xfade)
            out = out.append(piece, crossfade=xfade)

    out.export(out_file, format="mp3", bitrate="192k")
    return len(out) / 1000


if __name__ == "__main__":
    src = "sample3.mp3"
    pause_s = 1.0

    wav = make_wav(src)
    sound, rate = sf.read(wav, dtype="float32")

    tone_at, tone_level = quiet_spot(get_levels(sound, rate))

    quiet = nr.reduce_noise(y=sound, sr=rate, stationary=True)
    levels = get_levels(quiet, rate)
    bits, top, limit = loud_bits(levels, drop_db=20)
    good = fix_bits(join_bits(bits), len(sound) / rate)

    out_file = f"clean_{pause_s}s_roomtone.mp3"
    new_len = glue_parts(src, good, pause_s, tone_at, out_file)

    print(f"Room tone: at {tone_at:.2f}s ({tone_level:.1f} dB)")
    print(f"Parts: {len(good)}")
    print(f"Length: {len(sound) / rate:.1f}s -> {new_len:.1f}s")
    print(f"Saved: {out_file}")
