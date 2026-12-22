import subprocess
from pathlib import Path
RATE = 16000

def make_wav(src):
    src = Path(src)
    dst =src.with_name(src.stem + "_Rate16k.wav")
    subprocess.run(
        ["ffmpeg","-y", "-loglevel","error", "-i", str(src), "-ac", "1", "-ar", str(RATE), str(dst)], check=True,
    )
    return dst
