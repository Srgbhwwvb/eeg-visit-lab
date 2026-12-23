"""Paired positions within a single visit. Optional PyTorch, no saved patient data."""

import argparse
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt
from threadpoolctl import threadpool_limits

from .benchmark import compare
from .cohort import clean, save, scan
from .edf import FS, read_edf
from .extended import summarize
from .features import extract
from .study import SEED, folds, metrics


def segments(rec):
    """Five 4-second windows at each end. No time, duration or other visit enters."""
    x = rec.samples
    if x.shape[1] < 20:
        raise ValueError("Для нейросети нужны 20 секунд.")
    ok = np.asarray(extract(rec, True)["valid"])
    signal = sosfiltfilt(
        butter(3, (1, 42), fs=FS, btype="bandpass", output="sos"), x.reshape(6, -1)
    )
    v = signal.reshape(x.shape)
    z = np.stack([v[:, :20], v[:, -20:]])
    m = np.stack([ok[:, :20], ok[:, -20:]])
    scale = summarize(np.where(m, z.std(-1), np.nan), axis=(0, 2))
    z = np.where(
        m[..., None],
        z / np.maximum(np.nan_to_num(scale[None, :, None, None]), 0.5),
        0.0,
    )
    return np.clip(z, -6, 6).reshape(2, 6, 5, 4 * FS).transpose(2, 0, 1, 3).astype("f")


def tensors(root, pairs):
    visits = []
    for person, pair in pairs.items():
        for tasks in pair["tasks"]:
            windows = []
            for row in tasks:
                rec = read_edf(
                    (Path(root) / person / row["visit"] / row["name"]).read_bytes()
                )
                if rec.digest != row["digest"]:
                    raise ValueError("Изменился исходный файл.")
                windows.append(segments(rec))
            visits.append(np.concatenate(windows))
    return visits


def network(style):
    """Small EEGNet-inspired or shallow log-power encoder. Same two-position head."""
    import torch
    from torch import nn

    if style not in ("compact", "power"):
        raise ValueError(style)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.temporal = nn.Conv1d(1, 8, 31, stride=2, padding=15, bias=False)
            self.spatial = nn.Conv1d(
                8 * 6, 16, 1, groups=8 if style == "compact" else 1, bias=False
            )
            self.normal = nn.BatchNorm1d(16)
            if style == "compact":
                self.local = nn.Sequential(
                    nn.ELU(),
                    nn.AvgPool1d(4),
                    nn.Dropout(0.2),
                    nn.Conv1d(16, 16, 15, groups=16, padding=7, bias=False),
                    nn.Conv1d(16, 16, 1, bias=False),
                    nn.BatchNorm1d(16),
                    nn.ELU(),
                )
            self.out = nn.Sequential(
                nn.BatchNorm1d(32), nn.Dropout(0.4), nn.Linear(32, 1)
            )

        def forward(self, x):
            # One row is a matched pair of early and late windows of one task.
            if x.ndim != 4 or x.shape[1:3] != (2, 6):
                raise ValueError("Ожидается пара шестиканальных фрагментов.")
            n = len(x)
            h = self.temporal(x.reshape(-1, 1, x.shape[-1]))
            h = h.reshape(n * 2, 6, 8, -1).transpose(1, 2).reshape(n * 2, 48, -1)
            h = self.normal(self.spatial(h))
            if style == "compact":
                h = self.local(h).mean(-1)
            else:
                h = torch.log(1e-5 + h.square().mean(-1))
            a, b = h.reshape(n, 2, -1).unbind(1)
            return self.out(torch.cat([(a + b) / 2, b - a], 1)).flatten()

    return Net()


def predict_fold(items, tr, te, style, seed, epochs=24):
    import torch

    if np.intersect1d(tr, te).size:
        raise ValueError("Пересечение участников.")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = network(style)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.02)
    loss = torch.nn.BCEWithLogitsLoss()
    train_idx = (2 * tr[:, None] + np.arange(2)).ravel()
    test_idx = (2 * te[:, None] + np.arange(2)).ravel()
    for _ in range(epochs):
        # Each visit contributes equally, even if a recording is missing.
        for batch in np.array_split(
            rng.permutation(train_idx), max(1, len(train_idx) // 48)
        ):
            x = torch.stack([items[i][int(rng.integers(len(items[i])))] for i in batch])
            target = torch.tensor(batch % 2, dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            value = loss(model(x), target)
            value.backward()
            optimizer.step()
    model.eval()
    with torch.inference_mode():
        train_order = np.r_[train_idx, test_idx]
        scores = torch.cat(
            [model(x) for x in torch.cat([items[i] for i in train_order]).split(128)]
        )
        scores = np.array(
            [
                v.mean().item()
                for v in scores.split([len(items[i]) for i in train_order])
            ]
        )
        # Only the training distribution determines centering and scale.
        a, b = np.split(scores, [len(train_idx)])
        return ((b - a.mean()) / max(a.std(), 1e-6)).reshape(-1, 2)


def neural_cv(data, seeds=(11, 37, 89), epochs=24):
    import torch

    torch.set_num_threads(1)
    items = [torch.as_tensor(z) for z in data]
    n = len(items) // 2
    if len(items) != 2 * n:
        raise ValueError("Ожидались данные двух визитов.")
    runs = {}
    for style in ("compact", "power"):
        results = []
        for seed in seeds:
            p = np.empty((n, 2))
            for j, (tr, te) in enumerate(folds(n)):
                p[te] = predict_fold(items, tr, te, style, seed + j * 1000, epochs)
            results.append(p)
            m = metrics(p, draws=100)
            print(style, seed, round(m["accuracy"], 4), round(m["auc"], 4), flush=True)
        runs[style] = results
    return runs


def report(runs, ref):
    s = {k: np.mean(v, axis=0) for k, v in runs.items()}
    s["ensemble"] = (s["compact"] + s["power"]) / 2
    out = {k: compare(v, ref, False) for k, v in s.items()}
    for k, v in runs.items():
        out[k]["initializations"] = [metrics(p) for p in v]
    return out


def run(root, output):
    import torch

    from .features import SPECTRUM
    from .study import crossfit, matrix

    with threadpool_limits(1):
        pairs, _ = clean(scan(root))
        ref = crossfit(matrix(pairs, SPECTRUM)[1])
        data = tensors(root, pairs)
        res = report(neural_cv(data), ref)
        res.update(
            version=str(torch.__version__),
            epochs=24,
            seeds=[11, 37, 89],
            split_seed=SEED,
        )
    Path(output).mkdir(parents=True, exist_ok=True)
    save(Path(output) / "neural.json", res)
    return res


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Сравнение двух компактных моделей по ЭЭГ одного визита"
    )
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, default=Path(".local"))
    args = parser.parse_args()
    run(args.root, args.output)
