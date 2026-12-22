import os
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import uniform_filter1d


@dataclass
class Tuning:
    pause: float = 1.0
    remove_audience: bool = True
    pause_fill: str = "roomtone"
    use_sound_type: bool = True

    keep_bias: float = 0.5
    switch_cost: float = 2.0
    min_audience_score: float = 1.0
    max_island: float = 2.0
    pad_before: float = 0.20
    pad_after: float = 0.30
    min_pad: float = 0.20
    max_tail_follow: float = 1.5
    overlap_keep: float = 0.8
    masked_onset_extra: float = 0.3
    max_decay: float = 0.8
    min_pause: float = 0.7
    fade: float = 0.04

    def make_safer(self):
        self.keep_bias, self.min_audience_score, self.pad_after = 2.0, 2.0, 0.45
        return self

    def validate(self):
        if not 0.5 <= self.pause <= 10.0:
            raise ValueError("Pause must be between 0.5 and 10 seconds")
        if self.pause_fill not in ("roomtone", "silence"):
            raise ValueError("pause_fill must be roomtone or silence")
        return self


HOP = 0.02
SR = 16000


def smooth(x, seconds):
    return uniform_filter1d(x.astype(np.float64), max(1, int(round(seconds / HOP))), mode="nearest")


def runs(mask):
    edges = np.diff(np.concatenate([[False], mask.astype(bool), [False]]).astype(np.int8))
    return list(zip(np.where(edges == 1)[0], np.where(edges == -1)[0]))


def frame_features(audio16, progress=None):
    import librosa
    hop = int(HOP * SR)
    n = 1 + len(audio16) // hop
    level, mfcc = np.full(n, -140.0), np.zeros((n, 20))
    flatness, voicing, pitch = np.full(n, np.log(1e-6)), np.zeros(n), np.zeros(n)
    block, context = 60 * SR, 2 * SR
    melbank = librosa.filters.mel(sr=SR, n_fft=1024, n_mels=40, fmin=60, fmax=7600)
    for start in range(0, len(audio16), block):
        begin = max(0, start - context)
        chunk = audio16[begin:start + block + context]
        skip, first = (start - begin) // hop, start // hop
        count = min(n - first, block // hop)
        if np.max(np.abs(chunk)) < 1e-7:
            continue
        power = np.abs(librosa.stft(chunk, n_fft=1024, hop_length=hop, win_length=640)) ** 2
        k = min(count, power.shape[1] - skip)
        power = power[:, skip:skip + k]
        level[first:first + k] = 10 * np.log10(power.sum(0) / 1024 + 1e-14)
        mfcc[first:first + k] = librosa.feature.mfcc(S=np.log(melbank @ power + 1e-10), n_mfcc=20).T
        flatness[first:first + k] = np.log(librosa.feature.spectral_flatness(S=np.sqrt(power))[0] + 1e-6)
        f0, _, prob = librosa.pyin(chunk, fmin=70, fmax=700, sr=SR, frame_length=1280, hop_length=hop, center=True)
        k = min(count, len(prob) - skip)
        voicing[first:first + k] = np.nan_to_num(prob[skip:skip + k])
        pitch[first:first + k] = np.nan_to_num(f0[skip:skip + k])
        if progress:
            progress(min(1.0, (start + block) / len(audio16)))
    return {"level": level, "mfcc": mfcc, "flatness": flatness, "voicing": voicing, "pitch": pitch}


def noise_floor(level, silent):
    sound = ~silent
    if sound.sum() < 10:
        return -80.0
    smoothed = smooth(np.where(sound, level, np.median(level[sound])), 0.2)[sound]
    return float(max(np.percentile(smoothed, 1.5), np.median(smoothed) - 60))


FRAME_S = 0.05


def frame_db(audio, sr):
    n = int(sr * FRAME_S)
    frames = audio[: len(audio) // n * n].reshape(-1, n)
    return 20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-10)


def find_parts(db, drop_db=14):
    loud = np.percentile(db[db > -100], 90)
    limit = loud - drop_db
    parts = [[a * FRAME_S, b * FRAME_S] for a, b in runs(db > limit)]
    return parts, loud, limit


def merge_parts(parts, min_gap=0.4):
    merged = []
    for s, e in parts:
        if merged and s - merged[-1][1] < min_gap:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return merged


def clean_parts(parts, duration, min_len=0.3, pad=0.15):
    return [[round(max(0, s - pad), 2), round(min(duration, e + pad), 2)] for s, e in parts if e - s >= min_len]


MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")


def onnx_session(name):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, os.cpu_count() or 2)
    opts.log_severity_level = 3
    return ort.InferenceSession(os.path.join(MODEL_DIR, name), opts, providers=["CPUExecutionProvider"])


class VoicePrint:
    WINDOW = 160

    def __init__(self):
        self.session = onnx_session("speaker_encoder.onnx")

    def scan(self, audio16, step=10):
        import librosa
        mel = librosa.feature.melspectrogram(y=audio16, sr=16000, n_fft=400, hop_length=160, n_mels=40)
        mel = mel.astype(np.float32).T
        if len(mel) < self.WINDOW:
            mel = np.pad(mel, ((0, self.WINDOW - len(mel)), (0, 0)))
        starts = np.arange(0, len(mel) - self.WINDOW + 1, step)
        prints = np.concatenate([self.session.run(None, {"mels": np.stack([mel[s:s + self.WINDOW] for s in starts[b:b + 128]])})[0] for b in range(0, len(starts), 128)])
        return prints, (starts + self.WINDOW / 2) * 0.01
class SoundType:
    SR = 32000
    WINDOW_S = 5.0

    def __init__(self):
        self.session = onnx_session("audio_tagger_mn10.onnx")
        self.melbank = np.load(os.path.join(MODEL_DIR, "tagger_melbank.npy"))
        with open(os.path.join(MODEL_DIR, "audioset_labels.txt"), encoding="utf-8") as f:
            self.labels = f.read().split("\n")
        n = 800
        self.window = np.zeros(1024, np.float32)
        self.window[(1024 - n) // 2:(1024 + n) // 2] = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / (n - 1))

    def mel(self, x):
        x = np.pad(x[:, 1:] - 0.97 * x[:, :-1], ((0, 0), (512, 512)), mode="reflect")
        frames = 1 + (x.shape[1] - 1024) // 320
        idx = np.arange(1024)[None, :] + 320 * np.arange(frames)[:, None]
        power = np.abs(np.fft.rfft(x[:, idx] * self.window, axis=-1)) ** 2
        mel = np.einsum("mf,btf->bmt", self.melbank, power)
        return ((np.log(mel + 1e-5) + 4.5) / 5.0)[:, None].astype(np.float32)

    def predict(self, batch):
        return np.asarray(self.session.run(None, {"mel": self.mel(batch)})[0]).reshape(len(batch), -1)

    def scan(self, audio16, step_s=0.5, block=120):
        import librosa
        win16, step16, win32 = int(self.WINDOW_S * 16000), int(step_s * 16000), int(self.WINDOW_S * self.SR)
        if len(audio16) < win16:
            audio16 = np.pad(audio16, (0, win16 - len(audio16)))
        starts = np.arange(0, len(audio16) - win16 + 1, step16)
        probs = []
        for b in range(0, len(starts), block):
            group = starts[b:b + block]
            audio32 = librosa.resample(audio16[group[0]:group[-1] + win16].astype(np.float32), orig_sr=16000, target_sr=self.SR, res_type="soxr_hq")
            audio32 = np.pad(audio32, (0, win32))
            probs += [self.predict(np.stack([audio32[(s - group[0]) * 2:(s - group[0]) * 2 + win32] for s in group[c:c + 16]]).astype(np.float32)) for c in range(0, len(group), 16)]
        return np.concatenate(probs), (starts + win16 / 2) / 16000

    def columns(self, names):
        return [self.labels.index(n) for n in names]
def reciter_similarity(prints):
    reciter = np.median(prints, axis=0)
    return prints @ (reciter / np.linalg.norm(reciter))


def resemblyzer_prints(audio, sr, parts, win=1.0, hop=0.5):
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    from resemblyzer import VoiceEncoder
    encoder = VoiceEncoder("cpu", verbose=False)
    windows, prints = [], []
    for s, e in parts:
        t = s
        while t + win <= e:
            prints.append(encoder.embed_utterance(audio[int(t * sr):int((t + win) * sr)]))
            windows.append((t, t + win))
            t += hop
    return windows, np.array(prints)


def load_ecapa(folder="models/ecapa"):
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy
    local = os.path.abspath(folder)
    if os.path.isfile(os.path.join(local, "embedding_model.ckpt")):
        return EncoderClassifier.from_hparams(source=local, savedir=local, run_opts={"device": "cpu"}, local_strategy=LocalStrategy.NO_LINK, overrides={"pretrained_path": local})
    return EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", savedir=folder, run_opts={"device": "cpu"}, local_strategy=LocalStrategy.COPY)
def ecapa_prints(audio, sr, windows, model, batch=64):
    import torch

    #---
    chunks = [audio[int(s * sr):int(e * sr)] for s, e in windows]
    n = min(len(c) for c in chunks)
    chunks = np.stack([c[:n] for c in chunks])
    with torch.no_grad():
        prints = np.concatenate([model.encode_batch(torch.from_numpy(chunks[i:i + batch])).squeeze(1).numpy() for i in range(0, len(chunks), batch)])
    return prints / np.linalg.norm(prints, axis=1, keepdims=True)


RECITER_SOUNDS = ["Music", "Chant", "Mantra", "Singing", "Vocal music", "Male singing", "Middle Eastern music", "Carnatic music", "Music of Asia", "Musical instrument", "Classical music", "Song"]
RECITER_CORE = ["Music", "Chant", "Mantra", "Singing"]
AUDIENCE_SOUNDS = ["Speech", "Male speech, man speaking", "Female speech, woman speaking", "Child speech, kid speaking", "Conversation", "Narration, monologue", "Chatter", "Crowd", "Hubbub, speech noise, speech babble", "Cheering", "Applause", "Shout", "Yell", "Children shouting", "Laughter", "Clapping", "Whoop", "Battle cry", "Babbling"]
AUDIENCE_CORE = ["Speech", "Crowd", "Chatter", "Cheering", "Hubbub, speech noise, speech babble"]


class Evidence:
    pass

def sound_type_track(audio16, times, log):
    try:
        log("  - Sound type model")
        model = SoundType()
        probs, centers = model.scan(audio16, step_s=0.5)
        reciter = probs[:, model.columns(RECITER_SOUNDS)].max(1) + 0.5 * probs[:, model.columns(RECITER_CORE)].sum(1)
        audience = probs[:, model.columns(AUDIENCE_SOUNDS)].max(1) + 0.5 * probs[:, model.columns(AUDIENCE_CORE)].sum(1)
        return np.interp(times, centers, np.log((reciter + 0.02) / (audience + 0.02)))
    except Exception as ex:
        log(f"    Sound type model failed, skipping it: {ex}")
        return None


def reciter_voice(prints, seed):
    center = prints[seed].mean(0)
    for _ in range(6):
        center /= np.linalg.norm(center) + 1e-9
        sim = prints @ center
        center = prints[seed & (sim >= np.percentile(sim[seed], 35))].mean(0)
    center /= np.linalg.norm(center) + 1e-9
    sim = prints @ center
    spread = sim[seed & (sim >= np.percentile(sim[seed], 35))]
    return sim, float(np.median(sim[seed])), float(max(0.05, np.std(spread)))


def pick_seed(level, voicing, sound, floor):
    seed = (level > floor + 15) & (voicing > 0.45) & (sound > -0.3)
    if seed.sum() < 20:
        seed = (level > floor + 10) & (voicing > 0.3)
    if seed.sum() < 5:
        seed = level > floor + 6
    if seed.sum() < 1:
        seed = np.ones(len(level), bool)
    return seed


def self_labels(ev, voicing_slow):
    labels = np.full(ev.n, -1)
    sure_reciter = ev.active & (ev.voice_z > -1.0) & (voicing_slow > 0.35) & (ev.level > ev.floor + 12)
    sure_audience = ev.active & (ev.voice_z < -2.5) & (voicing_slow < 0.2) & (ev.level > ev.floor + 6)
    if ev.sound is not None:
        sure_reciter &= ev.sound > -0.3
        sure_audience &= ev.sound < 0.0
    margin = int(0.1 / HOP)
    for mask, value, min_len in ((sure_reciter, 1, 0.5), (sure_audience, 0, 0.4)):
        for a, b in runs(mask):
            if (b - a) * HOP >= min_len:
                labels[a + margin:b - margin] = value
    return labels


def frame_classifier(ev, feats, voicing_slow):
    act = ev.active
    mfcc = feats["mfcc"] - feats["mfcc"][act].mean(0) if act.any() else feats["mfcc"]
    rel_level = ev.level - np.median(ev.level[act]) if act.any() else ev.level
    X = np.hstack([mfcc, np.stack([smooth(col, 0.4) for col in mfcc.T], 1), feats["voicing"][:, None], voicing_slow[:, None], smooth(feats["voicing"], 0.15)[:, None], feats["flatness"][:, None], smooth(feats["flatness"], 0.4)[:, None], rel_level[:, None], smooth(rel_level, 0.4)[:, None]])
    reciter_idx, audience_idx = np.where(ev.labels == 1)[0], np.where(ev.labels == 0)[0]
    ev.trained = len(audience_idx) * HOP >= 2.0 and len(reciter_idx) * HOP >= 5.0
    if not ev.trained:
        return 1 / (1 + np.exp(-np.clip(8 * (voicing_slow - 0.2), -4, 4)))
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(0)
    m = min(len(reciter_idx), len(audience_idx), 30000)
    pick = np.concatenate([rng.choice(reciter_idx, m, replace=False), rng.choice(audience_idx, m, replace=False)])
    scaler = StandardScaler().fit(X[pick])
    model = LogisticRegression(C=0.05, max_iter=3000).fit(scaler.transform(X[pick]), ev.labels[pick])
    return model.predict_proba(scaler.transform(X))[:, 1]


def analyze(audio16, use_sound_type=True, log=print, progress=None):
    report = progress or (lambda *a: None)
    ev = Evidence()

    log("  - Measuring sound features")
    feats = frame_features(audio16, progress=lambda f: report(0.05 + 0.35 * f))
    ev.n = len(feats["level"])
    ev.times = (np.arange(ev.n) + 0.5) * HOP
    ev.level, ev.voicing, ev.pitch = feats["level"], feats["voicing"], feats["pitch"]
    ev.silent = ev.level < -95
    ev.floor = noise_floor(ev.level, ev.silent)

    log("  - Reciter voice print")
    prints, centers = VoicePrint().scan(audio16, step=10)
    report(0.55)
    ev.sound = sound_type_track(audio16, ev.times, log) if use_sound_type else None
    report(0.7)

    level_w = np.interp(centers, ev.times, smooth(ev.level, 1.6))
    voicing_w = np.interp(centers, ev.times, smooth(ev.voicing, 1.6))
    sound_w = np.interp(centers, ev.times, ev.sound) if ev.sound is not None else np.zeros(len(centers))
    sim, mu, sd = reciter_voice(prints, pick_seed(level_w, voicing_w, sound_w, ev.floor))
    ev.voice_z = (np.interp(ev.times, centers, sim) - mu) / sd

    voicing_slow = smooth(ev.voicing, 0.5)
    ev.active = ~ev.silent & (smooth(ev.level, 0.1) > ev.floor + 6)
    ev.labels = self_labels(ev, voicing_slow)
    log(f"    Training: reciter {(ev.labels == 1).sum() * HOP:.0f}s, audience {(ev.labels == 0).sum() * HOP:.0f}s")
    ev.reciter_prob = frame_classifier(ev, feats, voicing_slow)
    report(0.8)
    return ev


def reciter_score(ev):
    p = np.clip(ev.reciter_prob, 1e-4, 1 - 1e-4)
    classifier = smooth(np.clip(np.log(p / (1 - p)), -6, 6), 0.3)
    voice = np.clip(ev.voice_z + 3.0, -4, 3)
    steady_note = smooth(((ev.voicing > 0.7) & (ev.pitch > 0)).astype(float), 1.6)
    voice = np.where(voice < 0, voice * (1 - steady_note), voice)
    score = 0.5 * classifier + 0.5 * voice
    if ev.sound is not None:
        score += 0.4 * np.clip(ev.sound * 1.5, -3, 3)
    return score


def sticky_path(score, switch_cost, scale=0.1):
    n = len(score)
    if n == 0:
        return np.zeros(0, bool)
    gain = scale * score / 2
    best_aud, best_rec = -gain[0], gain[0]
    came_from = np.zeros((n, 2), np.int8)
    for i in range(1, n):
        stay_aud, jump_aud = best_aud, best_rec - switch_cost
        stay_rec, jump_rec = best_rec, best_aud - switch_cost
        came_from[i] = (stay_aud < jump_aud, stay_rec >= jump_rec)
        best_aud, best_rec = max(stay_aud, jump_aud) - gain[i], max(stay_rec, jump_rec) + gain[i]
    path = np.zeros(n, bool)
    state = int(best_rec >= best_aud)
    for i in range(n - 1, -1, -1):
        path[i] = state == 1
        state = came_from[i, state]
    return path


def follow_note(ev, i, step, limit, max_gap=20):
    last = next((ev.pitch[q] for q in range(i, i - step * 15, -step) if 0 <= q < ev.n and ev.voicing[q] > 0.3 and ev.pitch[q] > 0), 0.0)
    j, gap, best = i, 0, i
    while 0 <= j + step < ev.n and abs(j + step - i) <= limit:
        j += step
        if ev.level[j] < ev.floor or ev.silent[j]:
            break
        f = ev.pitch[j]
        if ev.voicing[j] > 0.3 and f > 0 and (last == 0 or abs(np.log(f / last)) < 0.06):
            last, gap, best = f, 0, j
            continue
        gap += 1
        near = f > 0 and last > 0 and abs(np.log(f / last)) < 0.08 and ev.level[j] > ev.floor + 3
        if gap > (max_gap if near else 3):
            break
    return best


def label_frames(ev, cfg, score):
    active = ev.active.copy()
    for a, b in runs(~active):
        if (b - a) * HOP < 0.15 and a > 0 and b < ev.n:
            active[a:b] = True
    reciter = np.zeros(ev.n, bool)
    audience = np.zeros(ev.n, bool)
    for a, b in runs(active):
        reciter[a:b] = sticky_path(score[a:b] + cfg.keep_bias, cfg.switch_cost)
    for a, b in runs(active & ~reciter):
        mean = float(np.mean(score[a:b]))
        sure = ((b - a) * HOP >= 0.3 and mean < -cfg.min_audience_score) or mean < -2.5
        (audience if sure else reciter)[a:b] = True
    if not cfg.remove_audience:
        return active.copy(), np.zeros(ev.n, bool)
    for a, b in runs(reciter):
        boxed = a > 0 and audience[a - 1] and b < ev.n and audience[b]
        if (b - a) * HOP <= cfg.max_island and boxed and np.mean(score[a:b]) < 0.0:
            reciter[a:b], audience[a:b] = False, True
    return reciter, audience


def protect_end(ev, cfg, a, b, audience, level):
    window = int(0.6 / HOP)
    present = np.where(((ev.voicing > 0.3) | (ev.reciter_prob > 0.6))[max(a, b - window):b])[0]
    if len(present):
        b = max(a, b - window) + present[-1] + 1
    end = follow_note(ev, b - 1, +1, int(cfg.max_tail_follow / HOP)) + 1
    look = int(0.25 / HOP)
    if end < ev.n and end >= 5:
        voiced = np.where(ev.voicing[max(0, end - look):end] > 0.6)[0]
        if len(voiced) and audience[end:min(ev.n, end + int(0.3 / HOP))].any():
            j = max(0, end - look) + voiced[-1]
            if level[end:min(ev.n, end + 10)].mean() > level[max(0, j - 3):j + 1].mean() - 4:
                end = min(ev.n, end + int(cfg.overlap_keep / HOP))
    stop = end + int(cfg.pad_after / HOP)
    k = end
    while k < min(ev.n, stop) and not audience[k]:
        k += 1
    k = max(k, end + int(cfg.min_pad / HOP))
    limit, ref = min(ev.n, k + int(cfg.max_decay / HOP)), level[min(k, ev.n - 1)]
    while k < limit and not audience[k] and not ev.silent[k] and ev.floor + 4 < level[k] <= ref + 1.5:
        ref = min(ref, level[k])
        k += 1
    return min(ev.n * HOP, k * HOP)


def protect_start(ev, cfg, a, audience, level):
    start = follow_note(ev, a, -1, int(cfg.max_tail_follow / HOP))
    pad = cfg.pad_before
    look = int(0.3 / HOP)
    if start - look > 0 and audience[start - look:start].any():
        voiced = np.where(ev.voicing[start:min(ev.n, start + int(0.4 / HOP))] > 0.6)[0]
        ref = level[start + voiced[0]] if len(voiced) else level[min(ev.n - 1, start + 5)]
        if level[start - look:start].mean() > ref - 8:
            pad += cfg.masked_onset_extra
    return max(0.0, start * HOP - pad)


def segment(ev, cfg):
    score = reciter_score(ev)
    reciter, audience = label_frames(ev, cfg, score)
    level = smooth(ev.level, 0.06)
    spans = sorted([protect_start(ev, cfg, a, audience, level), protect_end(ev, cfg, a, b, audience, level)] for a, b in runs(reciter))
    merged = []
    for s in spans:
        if merged and s[0] <= merged[-1][1] + 1e-6:
            merged[-1][1] = max(merged[-1][1], s[1])
        else:
            merged.append(s)
    ev.reciter, ev.audience = reciter, audience
    return merged, [[a * HOP, b * HOP] for a, b in runs(audience)]


def classic_crowd_spans(windows, is_crowd, protect=0.2):
    spans = []
    for (s, e), crowd in zip(windows, is_crowd):
        if not crowd:
            continue
        if spans and s <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], e)
        else:
            spans.append([s, e])
    return [[round(s + protect, 2), round(e - protect, 2)] for s, e in spans if e - s > 2 * protect]
