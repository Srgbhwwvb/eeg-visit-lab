"""Research-only case/control model. Never infer reference labels from visit order."""

import csv
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from .cohort import save
from .edf import read_edf
from .short import NAMES, apply, fit, fixed_features
from .study import SEED, ci


def read_labels(path):
    """One preselected Schulte recording and independent assessment per person."""
    base = Path(path).resolve().parent
    people = set()
    seen = set()
    data = []
    labels = []
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != ["participant", "recording", "reference"]:
            raise ValueError("Ожидается заголовок participant,recording,reference.")
        for i, row in enumerate(reader, 2):
            person = (row["participant"] or "").strip().casefold()
            label = row["reference"]
            filename = row["recording"]
            if (
                not person
                or not filename
                or label not in ("case", "control")
                or None in row
            ):
                raise ValueError(
                    f"Строка {i}. Проверьте код, путь и независимую метку case или control."
                )
            if person in people:
                raise ValueError(
                    f"Строка {i}. Повтор участника. Выберите одну запись на человека."
                )
            people.add(person)
            source = (base / filename).resolve()
            if (
                not source.is_relative_to(base)
                or not source.is_file()
                or source.stem.casefold() == "покой"
            ):
                raise ValueError(
                    f"Строка {i}. Нужна запись задания в папке набора или её подкаталоге."
                )
            rec = read_edf(source.read_bytes())
            if rec.digest in seen:
                raise ValueError(f"Строка {i}. Найдена копия сигнала.")
            seen.add(rec.digest)
            x = fixed_features(rec)
            if x is None:
                raise ValueError(f"Строка {i}. Непригодны первые 20 секунд.")
            data.append(x)
            labels.append(int(label == "case"))
    if min(Counter(labels)[v] for v in (0, 1)) < 5:
        raise ValueError(
            "Для пяти блоков нужно минимум пять разных участников каждого класса."
        )
    return np.array(data), np.array(labels)


def train_reference(path, output):
    x, y = read_labels(path)

    def train(idx):
        count = np.bincount(y[idx], minlength=2)
        weight = len(idx) / (2 * count[y[idx]])
        return fit(x[idx], y[idx] * 2 - 1, weight, len(NAMES))

    with threadpool_limits(1):
        scores = np.zeros(len(y))
        for tr, te in StratifiedKFold(
            n_splits=5, shuffle=True, random_state=SEED
        ).split(x, y):
            params = train(tr)
            scores[te] = apply(params, x[te]).sum(-1) + params["bias"]
        model = train(np.arange(len(y)))
    ok = (scores >= 0) == y
    rng = np.random.default_rng(SEED)
    parts = [ok[y == j] for j in (0, 1)]
    samples = [rng.choice(g, size=(2000, len(g))).mean(1) for g in parts]
    valid = {
        "n": len(y),
        "controls": len(parts[0]),
        "cases": len(parts[1]),
        "specificity": float(parts[0].mean()),
        "sensitivity": float(parts[1].mean()),
        "accuracy": float((parts[0].mean() + parts[1].mean()) / 2),
        "accuracy_ci": ci((samples[0] + samples[1]) / 2),
        "auc": float(roc_auc_score(y, scores)),
    }
    model.update(validation=valid, target="external_reference_v1")
    Path(output).mkdir(exist_ok=True, parents=True)
    save(Path(output) / "reference.json", model)
    return valid
