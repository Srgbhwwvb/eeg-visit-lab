"""Offline inference shared between the CLI and the local web interface."""

import json
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, render_template, request

from .edf import MAX_BYTES, read_edf, synthetic
from .features import aggregate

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


def analyze(groups, model, mode="visit", preview=False):
    from .features import extract

    if mode not in ("visit", "first", "pair", "qc"):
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
    for group_index, blobs in enumerate(groups):
        if not 1 <= len(blobs) <= (1 if mode in ("first", "qc") else 5):
            raise ValueError(
                "Нужна одна запись для одиночного режима или до пяти файлов на визит."
            )
        features = []
        dates = set()
        for index, data in enumerate(blobs):
            try:
                rec = read_edf(data)
            except (ValueError, UnicodeError, OverflowError) as err:
                raise ValueError(
                    f"Запись {index + 1} не читается. Проверьте формат EDF+C и калибровку."
                ) from err
            if rec.digest in seen:
                raise ValueError(
                    "Обнаружена копия сигнала. Уберите повторы и проверьте оба визита."
                )
            seen.add(rec.digest)
            item = extract(rec, preview)
            item.update(group="AB"[group_index], number=index + 1)
            out["records"].append(item)
            if not item["error"]:
                features.append(item["features"])
                dates.add(rec.date)
        if len(dates) > 1:
            raise ValueError("Внутри одного визита найдены записи за разные дни.")
        selected.append(features)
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
    count = 1 if mode in ("first", "qc") else 5
    return [
        [
            synthetic(
                100 + j * 10 + i, seconds=44 + 2 * i + 6 * (1 - j), damage=i % 2 == 0
            )
            for i in range(count)
        ]
        for j in range(2 if mode == "pair" else 1)
    ]


def webapp(model):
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
        return render_template("index.html", ready=model is not None)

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
            result = analyze(groups, model, mode, True)
            result["demo"] = is_demo
            return jsonify(result)
        except ValueError as exc:
            return jsonify(error=str(exc)), 400

    return app
