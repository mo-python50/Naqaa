import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from .detect import HOP, runs


VIDEO_EXT = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv", ".wmv", ".m4v", ".mpg", ".mpeg", ".3gp", ".ts"}
CODECS = {".mp3": ["-c:a", "libmp3lame", "-b:a", "{br}"], ".m4a": ["-c:a", "aac", "-b:a", "{br}"], ".aac": ["-c:a", "aac", "-b:a", "{br}"], ".mp4": ["-c:a", "aac", "-b:a", "{br}"], ".flac": ["-c:a", "flac"], ".ogg": ["-c:a", "libvorbis", "-q:a", "6"], ".opus": ["-c:a", "libopus", "-b:a", "128k"]}
NO_WINDOW = 0x08000000 if sys.platform.startswith("win") else 0


def find_tool(name="ffmpeg"):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    local = [os.path.join(root, "ffmpeg", "bin", name + ".exe"), os.path.join(root, "ffmpeg", name + ".exe"), os.path.join(root, "ffmpeg", "bin", name), os.path.join(root, name + ".exe")]
    found = next((p for p in local if os.path.isfile(p)), None) or shutil.which(name)
    if found:
        return found
    if name == "ffmpeg":
        try:
            import imageio_ffmpeg
            return imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            pass
    raise FileNotFoundError("ffmpeg not found. Install it or put ffmpeg.exe in an ffmpeg folder here.")


def run(cmd):
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=NO_WINDOW)
    if result.returncode != 0:
        raise RuntimeError("ffmpeg error:\n" + result.stderr.decode("utf-8", "replace")[-2000:])
    return result


def describe(path):
    info = {"sr": None, "channels": None, "bitrate": None, "has_video": False, "duration": None}
    try:
        out = run([find_tool("ffprobe"), "-v", "error", "-print_format", "json", "-show_streams", "-show_format", path])
        data = json.loads(out.stdout.decode("utf-8", "replace"))
        audio = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), {})
        info["sr"] = int(audio.get("sample_rate", 0)) or None
        info["channels"] = int(audio.get("channels", 0)) or None
        info["bitrate"] = int(audio["bit_rate"]) if audio.get("bit_rate") else None
        info["has_video"] = any(s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic", 0) for s in data.get("streams", []))
        fmt = data.get("format", {})
        info["duration"] = float(fmt["duration"]) if fmt.get("duration") else None
        if info["bitrate"] is None and fmt.get("bit_rate") and not info["has_video"]:
            info["bitrate"] = int(fmt["bit_rate"])
    except Exception:
        text = subprocess.run([find_tool(), "-hide_banner", "-i", path], stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=NO_WINDOW).stderr.decode("utf-8", "replace")
        m = re.search(r"Audio:.*?(\d+) Hz, (mono|stereo|[\d.]+ channels|5\.1)", text)
        if m:
            info["sr"], info["channels"] = int(m.group(1)), 1 if m.group(2) == "mono" else 2
        info["has_video"] = bool(re.search(r"Stream #.*Video:", text)) and "attached pic" not in text
        m = re.search(r"Audio:.*?(\d+) kb/s", text)
        info["bitrate"] = int(m.group(1)) * 1000 if m else None
    return info


def load_audio(path):
    info = describe(path)
    sr, ch = info["sr"] or 44100, min(info["channels"] or 2, 2)
    out = run([find_tool(), "-nostdin", "-v", "error", "-i", path, "-map", "0:a:0", "-vn", "-f", "f32le", "-acodec", "pcm_f32le", "-ac", str(ch), "-ar", str(sr), "-"])
    return np.frombuffer(out.stdout, dtype=np.float32).reshape(-1, ch), sr, info


def to_mono16k(audio, sr):
    import librosa
    mono = audio.mean(1) if audio.ndim == 2 else audio
    if sr != 16000:
        mono = librosa.resample(mono.astype(np.float32), orig_sr=sr, target_sr=16000, res_type="soxr_hq")
    return mono.astype(np.float32)


def save_audio(audio, sr, out_path, bitrate=None):
    audio = np.clip(audio, -1.0, 1.0).astype(np.float32)
    ch = 1 if audio.ndim == 1 else audio.shape[1]
    br = f"{max(128, min(320, int((bitrate or 192000) / 1000)))}k"
    codec = CODECS.get(os.path.splitext(out_path)[1].lower(), ["-c:a", "pcm_s16le"])
    with tempfile.TemporaryDirectory() as tmp:
        raw = os.path.join(tmp, "x.f32")
        audio.tofile(raw)
        run([find_tool(), "-nostdin", "-v", "error", "-y", "-f", "f32le", "-ar", str(sr), "-ac", str(ch), "-i", raw] + [c.format(br=br) for c in codec] + [out_path])


def save_video(src, out_path, timeline, audio, sr, log=print):
    with tempfile.TemporaryDirectory() as tmp:
        wav = os.path.join(tmp, "a.wav")
        save_audio(audio, sr, wav)
        filters, last_end = [], 0.0
        for k, part in enumerate(timeline):
            if part[0] == "orig":
                filters.append(f"[0:v]trim=start={part[1]:.4f}:end={part[2]:.4f},setpts=PTS-STARTPTS[v{k}]")
                last_end = part[2]
            else:
                filters.append(f"[0:v]trim=start={max(0, last_end - 0.1):.4f}:end={max(last_end, 0.1):.4f}," f"setpts=PTS-STARTPTS,tpad=stop_mode=clone:stop_duration={part[1]:.4f}," f"trim=duration={part[1]:.4f}[v{k}]")
        filters.append("".join(f"[v{k}]" for k in range(len(timeline))) + f"concat=n={len(timeline)}:v=1:a=0[vout]")
        script = os.path.join(tmp, "f.txt")
        with open(script, "w", encoding="utf-8") as f:
            f.write(";\n".join(filters))
        log("  - Making video (this can take a while)")
        run([find_tool(), "-nostdin", "-v", "error", "-y", "-i", src, "-i", wav, "-filter_complex_script", script, "-map", "[vout]", "-map", "1:a", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest", out_path])


def to_wav16k(src):
    src = Path(src)
    dst = src.with_name(src.stem + "_Rate16k.wav")
    run([find_tool(), "-nostdin", "-v", "error", "-y", "-i", str(src), "-vn", "-ac", "1", "-ar", "16000", str(dst)])
    return dst


def fade_curves(n):
    x = (np.arange(n) + 0.5) / max(1, n)
    return np.sin(0.5 * np.pi * x), np.cos(0.5 * np.pi * x)


def crossfade(a, b, n):
    n = int(min(n, len(a), len(b)))
    if n <= 0:
        return np.concatenate([a, b])
    fade_in, fade_out = fade_curves(n)
    return np.concatenate([a[:-n], a[-n:] * fade_out[:, None] + b[:n] * fade_in[:, None], b[n:]])


class RoomTone:
    def __init__(self, audio, sr, ev, kept, log=print, seed=0):
        self.audio, self.sr = audio, sr
        self.rng = np.random.default_rng(seed)
        quiet = ~ev.silent & ~ev.audience & (ev.level < ev.floor + 3) & (ev.voicing < 0.3) & ~kept
        self.pieces = [(int((a * HOP + 0.04) * sr), int((b * HOP - 0.04) * sr)) for a, b in runs(quiet) if (b - a) * HOP >= 0.25]
        self.pieces = [(s, e) for s, e in self.pieces if e - s > int(0.15 * sr)]
        total = sum(e - s for s, e in self.pieces) / sr
        self.synth = self.synthesize(ev) if total < 1.0 else None
        source = "generated" if self.synth is not None else "from the recording"
        log(f"    Pause tone: {source} ({total:.1f}s clean tone)")

    def synthesize(self, ev, seconds=12.0):
        nfft, hop, win = 2048, 512, np.hanning(2048)
        frames = np.where(~ev.silent)[0]
        length, channels = int(seconds * self.sr), self.audio.shape[1]
        if len(frames) < 10:
            return np.zeros((length, channels), np.float32)
        picks = frames[::max(1, len(frames) // 3000)]
        shapes = []
        for ch in range(channels):
            spectra = [np.abs(np.fft.rfft(seg * win)) ** 2 for seg in (self.audio[max(0, c - nfft // 2):c + nfft // 2, ch] for c in (int((f + 0.5) * HOP * self.sr) for f in picks)) if len(seg) == nfft and np.any(seg)]
            spectra = np.array(spectra) if spectra else np.full((1, nfft // 2 + 1), 1e-12)
            shapes.append(np.sqrt(np.percentile(spectra, 10, axis=0) / 0.105))
        count = length // hop + 4
        out = np.zeros((count * hop + nfft, channels))
        for ch in range(channels):
            for i in range(count):
                phase = np.exp(2j * np.pi * self.rng.random(nfft // 2 + 1))
                out[i * hop:i * hop + nfft, ch] += np.fft.irfft(shapes[ch] * phase) * win
        return (out / 1.5)[nfft:nfft + length].astype(np.float32)

    def get(self, seconds):
        n, channels, xf = int(round(seconds * self.sr)), self.audio.shape[1], int(0.05 * self.sr)
        if n <= 0:
            return np.zeros((0, channels), np.float32)
        if self.synth is not None:
            out = np.zeros((0, channels), np.float32)
            while len(out) < n + xf:
                st = int(self.rng.integers(0, max(1, len(self.synth) - n - xf)))
                piece = self.synth[st:st + n + 2 * xf]
                out = crossfade(out, piece, xf) if len(out) else piece
            return out[:n].astype(np.float32)
        order, out, k = self.rng.permutation(len(self.pieces)), None, 0
        while out is None or len(out) < n:
            s, e = self.pieces[order[k % len(order)]]
            out = self.audio[s:e].copy() if out is None else crossfade(out, self.audio[s:e], xf)
            k += 1
        return out[:n].astype(np.float32)


class Tape:
    def __init__(self, channels):
        self.parts, self.channels = [], channels

    def tail(self, n):
        while len(self.parts) > 1 and len(self.parts[-1]) < n:
            last = self.parts.pop()
            self.parts.append(np.concatenate([self.parts.pop(), last]))
        return self.parts[-1] if self.parts else np.zeros((0, self.channels), np.float32)

    def add(self, x):
        if len(x):
            self.parts.append(np.asarray(x, np.float32))

    def add_crossfaded(self, x, n):
        last = self.tail(n)
        n = int(min(n, len(last), len(x)))
        if n <= 0:
            return self.add(x)
        fade_in, fade_out = fade_curves(n)
        last[-n:] = last[-n:] * fade_out[:, None] + x[:n] * fade_in[:, None]
        self.add(x[n:])

    def audio(self):
        return np.concatenate(self.parts) if self.parts else np.zeros((0, self.channels), np.float32)


def group_passages(keep, audience_mask, min_pause):
    groups = []
    for t0, t1 in keep:
        if groups and t0 - groups[-1][1] < min_pause and not audience_mask[int(groups[-1][1] / HOP):int(t0 / HOP) + 1].any():
            groups[-1][1] = t1
        else:
            groups.append([t0, t1])
    return groups


def compose(audio, sr, ev, keep, audience, cfg, log=print):
    pause, channels = cfg.pause, audio.shape[1]
    fade_out_n, fade_in_n, inner_xf = int(0.15 * sr), int(cfg.fade * sr), int(0.1 * sr)
    sample = lambda t: int(round(t * sr))

    audience_mask = np.zeros(ev.n + 1, bool)
    for a, b in audience:
        audience_mask[int(a / HOP):int(b / HOP) + 1] = True
    groups = group_passages(keep, audience_mask, cfg.min_pause)
    kept = np.zeros(ev.n, bool)
    for a, b in groups:
        kept[int(a / HOP):int(b / HOP) + 1] = True
    room = RoomTone(audio, sr, ev, kept, log=log)
    bed = (lambda s: np.zeros((int(round(s * sr)), channels), np.float32)) if cfg.pause_fill == "silence" else room.get

    def tail_into(fill, end):
        tail = audio[end:min(len(audio), end + fade_out_n)]
        n = min(fade_out_n, len(tail), len(fill))
        if n > 0:
            fade_in, fade_out = fade_curves(n)
            fill[:n] = fill[:n] * fade_in[:, None] + tail[:n] * fade_out[:, None]
        return fill

    tape, timeline = Tape(channels), []
    if not groups:
        return tape.audio(), groups, timeline

    lead = min(pause, 0.5)
    intro = bed(lead)
    ramp = np.linspace(0, 1, min(len(intro), int(0.25 * sr)))[:, None]
    intro[:len(ramp)] *= ramp
    tape.add(intro)
    timeline.append(("hold", lead))
    joined = True

    for k, (t0, t1) in enumerate(groups):
        s0, s1 = sample(t0), sample(t1)
        if joined:
            pre = max(0, s0 - fade_in_n)
            tape.add_crossfaded(audio[pre:s1], s0 - pre)
        else:
            tape.add(audio[s0:s1])
        timeline.append(("orig", t0, t1))

        if k == len(groups) - 1:
            outro = tail_into(bed(min(pause, 1.0)), s1)
            ramp = np.linspace(1, 0, min(len(outro), int(0.4 * sr)))[:, None]
            outro[len(outro) - len(ramp):] *= ramp
            tape.add(outro)
            timeline.append(("hold", min(pause, 1.0)))
            break

        nxt = groups[k + 1][0]
        i0, i1 = int(t1 / HOP), int(nxt / HOP)
        natural = (cfg.pause_fill == "roomtone" and not audience_mask[i0:i1 + 1].any() and ev.silent[i0:i1 + 1].mean() < 0.05)
        gap = nxt - t1
        if natural and gap <= pause:
            half = gap / 2
            filler = bed(max(0.0, pause - gap) + 2 * inner_xf / sr)
            tape.add(crossfade(crossfade(audio[s1:sample(t1 + half)], filler, inner_xf), audio[sample(nxt - half):sample(nxt)], inner_xf))
        elif natural:
            half = pause / 2
            tape.add(crossfade(audio[s1:sample(t1 + half) + inner_xf // 2], audio[sample(nxt - half) - inner_xf // 2:sample(nxt)], inner_xf))
        else:
            tape.add(tail_into(bed(pause), s1))
        joined = not natural
        timeline.append(("hold", pause))
    return tape.audio(), groups, timeline


def quiet_second(db, frame_s, length_s=1.0):
    win = int(length_s / frame_s)
    levels = [db[i:i + win].mean() if (db[i:i + win] > -100).all() else np.inf for i in range(len(db) - win)]
    best = int(np.argmin(levels))
    return best * frame_s, levels[best]


def rebuild(src, parts, gap_s, tone_start, out_path, xfade=40):
    from pydub import AudioSegment
    audio = AudioSegment.from_file(str(src))
    tone = audio[int(tone_start * 1000):int((tone_start + 1.0) * 1000)]
    gap = tone
    while len(gap) < gap_s * 1000:
        gap = gap.append(tone, crossfade=50)
    gap = gap[:int(gap_s * 1000)]
    result = audio[int(parts[0][0] * 1000):int(parts[0][1] * 1000)]
    for s, e in parts[1:]:
        result = result.append(gap, crossfade=xfade).append(audio[int(s * 1000):int(e * 1000)], crossfade=xfade)
    result.export(out_path, format="mp3", bitrate="192k")
    return len(result) / 1000
