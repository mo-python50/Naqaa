from pathlib import Path
from pydub import AudioSegment

#SUSPECTS = [
#    (27.5, 31.5), (46.7, 51.7), (65.2, 66.2),
#    (84.1, 85.1), (108.4, 109.4), (291.2, 293.8),
#]
#SUSPECTS = [
#    (24.5, 26.0), (34.5, 35.5), (37.5, 40.5),
#    (44.2, 45.2), (79.3, 80.3), (126.8, 130.3),
#    (294.2, 296.2),
#]

SUSPECTS = [
    (2.5, 3.5), (32.0, 33.5), (64.7, 65.7), (294.8, 296.2),
]

def save_clips(src, spans, folder="suspects", context=1.0):
    sound = AudioSegment.from_file(src)
    out = Path(folder)
    out.mkdir(exist_ok=True)
    for n, (s, e) in enumerate(spans, 1):
        a = max(0, s - context)
        b = e + context
        clip = sound[int(a * 1000):int(b * 1000)]
        name = out / f"{n:02d}_{s:.1f}-{e:.1f}.mp3"
        clip.export(name, format="mp3")
        print(f"{name}  ({a:.1f} to {b:.1f})")


if __name__ == "__main__":
    save_clips("sample.mp3", SUSPECTS, folder="suspects4")
