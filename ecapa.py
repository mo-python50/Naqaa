import numpy as np
import torch
from speechbrain.inference.speaker import EncoderClassifier
from speechbrain.utils.fetching import LocalStrategy


def get_model():
    return EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir="models/ecapa",
        run_opts={"device": "cpu"},
        local_strategy=LocalStrategy.COPY,
    )


def model_prints(sound, rate, wins, model, batch=64):
    chunks = [sound[int(s * rate):int(e * rate)] for s, e in wins]
    n = min(len(c) for c in chunks)
    chunks = np.stack([c[:n] for c in chunks])
    out = []
    with torch.no_grad():
        for i in range(0, len(chunks), batch):
            x = torch.from_numpy(chunks[i:i + batch])
            emb = model.encode_batch(x).squeeze(1).numpy()
            out.append(emb)
    prints = np.concatenate(out)
    return prints / np.linalg.norm(prints, axis=1, keepdims=True)
