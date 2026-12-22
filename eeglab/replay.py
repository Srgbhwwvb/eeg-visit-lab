"""Private fold coefficients for checking the original recordings in the application."""

from threadpoolctl import threadpool_limits

from .features import DURATION, SPECTRUM
from .followup import export_linear
from .study import differences, export, folds, matrix, train


def build(pairs, blocks, short_rows, short_fits):
    lookup = {
        r["digest"]: [i, j, int(r["task"])]
        for i, p in enumerate(pairs.values())
        for j, t in enumerate(p["tasks"])
        for r in t
    }
    subset = {p: i for i, p in enumerate(pairs)}
    assignments = [{} for _ in pairs]
    fits = {"main": [], "first": [], "short": short_fits}
    short_ids = [i for i, p in enumerate(short_rows) if all(p)]
    for f, (_, te) in enumerate(folds(len(short_ids))):
        for i in te:
            assignments[short_ids[i]]["short"] = f
    ids, first = matrix(pairs, SPECTRUM, "first")
    with threadpool_limits(1):
        if len(ids) >= 10:
            for f, (tr, te) in enumerate(folds(len(ids))):
                fits["first"].append(export(train(first[tr]), SPECTRUM))
                for i in te:
                    assignments[subset[ids[i]]]["first"] = f
        for f, (tr, te) in enumerate(folds(len(pairs))):
            models = {}
            for key, names in [
                ("spectrum", SPECTRUM),
                ("spectrum_duration", SPECTRUM + DURATION),
                ("pair_eeg", SPECTRUM),
                ("pair_both", SPECTRUM + DURATION),
                ("pair_time", DURATION),
            ]:
                _, x = matrix(pairs, names)
                if key.startswith("pair"):
                    x = differences(x)
                models[key] = export(train(x[tr]), names)
            models["experimental"] = export_linear(
                {k: blocks[k][tr] for k in ("shape", "behavior", "pauses")}
            )
            fits["main"].append(models)
            for i in te:
                assignments[i]["main"] = f
    return {"lookup": lookup, "assignments": assignments, "fits": fits}


def select(replay, groups, mode, model, extras, numbers):
    known = []
    for group in groups:
        known.append([replay["lookup"].get(r.digest) for _, r, _ in group])
    flat = [a for g in known for a in g]
    if not any(flat):
        return None
    if not all(flat) or len({v[0] for v in flat}) != 1:
        raise ValueError(
            "Смешаны записи разных участников или известные и неизвестные файлы. Проверьте комплект."
        )
    if any(len({v[1] for v in g}) > 1 for g in known) or (
        len(known) == 2 and all(known) and known[0][0][1] == known[1][0][1]
    ):
        raise ValueError("Проверьте разделение записей по визитам.")
    if mode == "first" and flat[0][2] != 1:
        raise ValueError("Для этой записи выберите «Одна ЭЭГ».")
    if mode in ("pair", "visit") and numbers is not None:
        for ids, rows, labels in zip(numbers, groups, known):
            if any(
                ids[i] and ids[i] != label[2] for (i, _, _), label in zip(rows, labels)
            ):
                raise ValueError(
                    "Номер файла не совпадает с заданием в исходном наборе."
                )
    part = replay["assignments"][flat[0][0]]
    key = {"single": "short", "first": "first"}.get(mode, "main")
    if key not in part:
        raise ValueError(
            "Запись не вошла в проверку этого режима. Откройте её в режиме контроля качества."
        )
    fit = replay["fits"][key][part[key]]
    extras = extras.copy()
    if key == "short":
        if extras.get("short"):
            extras["short"] = {**fit, "validation": extras["short"]["validation"]}
    elif key == "first":
        if model:
            model = {**model, "first": fit}
    else:
        if model:
            model = {**model, **fit}
        if extras.get("experimental"):
            extras["experimental"] = fit["experimental"]
    return model, extras
