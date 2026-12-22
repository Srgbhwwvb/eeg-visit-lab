"""Offline inference shared between the CLI and the local web interface."""

import json
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, render_template, request

from .edf import MAX_BYTES, read_edf, synthetic
from .features import aggregate
from .phase import inspect_phase
from .short import apply, fixed_features

DISCLAIMER = "Исследовательская оценка визита. По ней нельзя установить диагноз или эффект лечения."


def load_model(path):
    if not Path(path).exists():
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))


def score(model, vector):
    contrib = (vector - np.array(model["center"])) / model["scale"] * model["weights"]
    logit = float(model["bias"] + contrib.sum())
    return logit, [
        {"name": model["names"][i], "value": float(contrib[i])}
        for i in np.argsort(-abs(contrib))
    ]


def single_result(rec, mode, extras, out):
    reference = mode == "reference"
    block = extras.get("reference" if reference else "short")
    if reference and (not block or block.get("target") != "external_reference_v1"):
        out["message"] = (
            "Клинический класс не определён. Нужна модель с независимыми метками case и control. Этап обследования не заменяет эти метки."
        )
        return
    x = fixed_features(rec)
    if x is None:
        out["message"] = "Для оценки нужны пригодные первые 20 секунд задания."
        return
    if not block:
        out["message"] = "Для анализа короткой записи выполните команду verify."
        return
    terms = apply(block, x)
    logit = float(terms.sum() + block["bias"])
    labels = ["Контроль", "Случай"] if reference else ["До", "После"]
    out["predictions"].append(
        {
            "key": mode,
            "label": labels[int(logit > 0)] if abs(logit) > 1e-10 else "Равные оценки",
            "logit": logit,
            "bias": block["bias"],
            "validation": block["validation"],
            "contributions": [
                {"name": block["names"][i], "value": float(terms[i])}
                for i in np.argsort(-abs(terms))
            ],
        }
    )


def additional(visits, numbers, extras):
    from .extended import represent, visit
    from .followup import clock_seconds, evaluate_linear, pause_features
    from .verification import matched_times, order

    if numbers is None or any(
        any(i not in range(1, 6) for i in group) for group in numbers
    ):
        return {
            "message": "Для сравнения времени и пауз нужны файлы с номерами от 1 до 5, с расширением .edf или без него."
        }
    vectors = []
    times = []
    for group, ids in zip(visits, numbers):
        if len(set(ids)) != len(ids):
            raise ValueError("Повтор номера таблицы.")
        entries = sorted((ids[i], r, data) for i, r, data in group)
        timing = [
            (k, clock_seconds(data), r.samples.shape[1]) for k, r, data in entries
        ]
        times.append(matched_times(timing))
        if extras.get("experimental"):
            v = visit([represent(r) for _, r, _ in entries])
            vectors.append({**v, "pauses": pause_features(timing)})
    result = {}
    if vectors:
        result["scores"] = evaluate_linear(extras["experimental"], vectors)
    if len(times) == 2:
        result["matched"] = order(*times)
    return result


def analyze(groups, model, mode="visit", preview=False, *, extras=None, numbers=None):
    from .features import extract

    extras = extras or {}
    if numbers is not None and (
        len(numbers) != len(groups)
        or any(len(a) != len(b) for a, b in zip(groups, numbers))
    ):
        raise ValueError("Проверьте соответствие номеров и записей.")
    if mode not in ("visit", "first", "pair", "qc", "single", "reference"):
        raise ValueError("Неизвестный режим.")
    if len(groups) != (2 if mode == "pair" else 1):
        raise ValueError("Проверьте число визитов.")
    out = {
        "mode": mode,
        "warning": DISCLAIMER,
        "records": [],
        "predictions": [],
        "message": "",
    }
    seen = set()
    selected = []
    usable = []
    for group_index, blobs in enumerate(groups):
        if (
            not 1
            <= len(blobs)
            <= (1 if mode in ("first", "qc", "single", "reference") else 5)
        ):
            raise ValueError(
                "Нужна одна запись для одиночного режима или до пяти файлов на визит."
            )
        features = []
        group_records = []
        dates = set()
        for index, data in enumerate(blobs):
            try:
                rec = read_edf(data)
            except (ValueError, UnicodeError, OverflowError) as err:
                raise ValueError(
                    f"Запись {index + 1} не читается. Проверьте формат EDF+C и калибровку."
                ) from err
            reason = None
            if mode not in ("reference", "qc") and extras.get("replay"):
                reason = extras["replay"].get("blocked", {}).get(rec.digest)
            if rec.digest in seen and not reason:
                raise ValueError(
                    "Обнаружена копия сигнала. Уберите повторы и проверьте оба визита."
                )
            seen.add(rec.digest)
            item = extract(rec, True)
            if reason:
                item["error"] = reason
            item["phase"] = (
                []
                if item["error"]
                else inspect_phase(rec.samples, np.asarray(item["valid"]))
            )
            if not preview:
                del item["heat"], item["valid"]
            item.update(group="AB"[group_index], number=index + 1)
            out["records"].append(item)
            if not item["error"]:
                features.append(item["features"])
                dates.add(rec.date)
                group_records.append((index, rec, data))
        if len(dates) > 1:
            raise ValueError("Внутри одного визита найдены записи за разные дни.")
        selected.append(features)
        usable.append(group_records)
    if mode not in ("reference", "qc") and extras.get("replay"):
        from .replay import select

        selection = select(extras["replay"], usable, mode, model, extras, numbers)
        if selection:
            model, extras = selection
            out["heldout"] = True
    if mode in ("single", "reference"):
        if not usable[0]:
            out["message"] = "Запись не прошла контроль качества."
        else:
            single_result(usable[0][0][1], mode, extras, out)
        return out
    if mode in ("visit", "pair") and min(map(len, selected)) >= 3:
        out["additional"] = additional(usable, numbers, extras)
    if mode == "qc":
        out["message"] = "Показано качество сигнала. Классификация отключена."
    elif min(map(len, selected)) < (1 if mode == "first" else 3):
        out["message"] = (
            "Недостаточно пригодных записей для оценки. Проверьте каналы и состав визита."
        )
    elif not model:
        out["message"] = (
            "Сигнал обработан. Для оценки визита сначала обучите модель локально."
        )
    else:
        keys = {
            "visit": ["spectrum", "spectrum_duration"],
            "first": ["first"],
            "pair": ["pair_eeg", "pair_time", "pair_both"],
        }[mode]
        for key in keys:
            if key not in model:
                continue
            block = model[key]
            vectors = [aggregate(rows, block["names"]) for rows in selected]
            z = vectors[1] - vectors[0] if mode == "pair" else vectors[0]
            logit, contrib = score(block, z)
            labels = ("A позже", "B позже") if mode == "pair" else ("До", "После")
            answer = labels[int(logit > 0)] if abs(logit) > 1e-10 else "Равные оценки"
            out["predictions"].append(
                {
                    "key": key,
                    "label": answer,
                    "logit": logit,
                    "contributions": contrib,
                    "bias": block["bias"],
                    "validation": model["validation"][key],
                }
            )
        if not out["predictions"]:
            out["message"] = "В модели нет параметров для выбранного режима."
    return out


def demo(mode):
    count = 1 if mode in ("first", "qc", "single", "reference") else 5
    groups = []
    for j in range(2 if mode == "pair" else 1):
        group = []
        start = 0
        for i in range(count):
            duration = 44 + 2 * i + 6 * (1 - j)
            raw = synthetic(100 + j * 10 + i, seconds=duration, damage=i % 2 == 0)
            stamp = f"10.{start // 60:02d}.{start % 60:02d}".encode()
            group.append(raw[:176] + stamp + raw[184:])
            start += duration + 12 - 3 * j
        groups.append(group)
    return groups


def webapp(model, extras=None):
    extras = extras or {}
    app = Flask(__name__)
    app.config.update(
        MAX_CONTENT_LENGTH=10 * MAX_BYTES + 65536,
        TRUSTED_HOSTS=["127.0.0.1", "localhost"],
    )

    @app.after_request
    def headers(response):
        response.headers["Cache-Control"] = "no-store"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; form-action 'self'; base-uri 'none'"
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.get("/")
    def index():
        return render_template(
            "index.html",
            ready=model is not None,
            reference=bool(extras.get("reference")),
            short=bool(extras.get("short")),
        )

    @app.errorhandler(413)
    def too_large(_):
        return jsonify(error="Превышен размер пакета."), 413

    @app.post("/analyze")
    def send():
        if request.headers.get("X-EEG-Lab") != "local":
            return jsonify(error="Запустите анализ из приложения."), 403
        mode = request.form.get("mode", "visit")
        try:
            is_demo = request.form.get("demo") == "1"
            groups = (
                demo(mode)
                if is_demo
                else [
                    [file.read(MAX_BYTES + 1) for file in request.files.getlist(k)]
                    for k in (["a", "b"] if mode == "pair" else ["a"])
                ]
            )
            numbers = None
            if is_demo:
                numbers = [list(range(1, len(g) + 1)) for g in groups]
            elif mode in ("visit", "pair"):
                nums = [
                    request.form.getlist(k + "_number")
                    for k in (["a", "b"] if mode == "pair" else ["a"])
                ]
                if any(nums):
                    numbers = [
                        [int(v) if v in ("1", "2", "3", "4", "5") else 0 for v in group]
                        for group in nums
                    ]
            result = analyze(groups, model, mode, True, extras=extras, numbers=numbers)
            result["demo"] = is_demo
            return jsonify(result)
        except ValueError as exc:
            return jsonify(error=str(exc)), 400

    return app
