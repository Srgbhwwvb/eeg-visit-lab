import json
import sys
import webbrowser
from argparse import ArgumentParser
from pathlib import Path

from .app import analyze, demo, load_model, webapp


def inputs(path, mode):
    if path.is_file():
        if mode not in ("first", "qc", "single", "reference"):
            raise ValueError("Для визита укажите папку с таблицами 1–5.")
        if mode != "qc" and path.stem.casefold() == "покой":
            raise ValueError("Запись покоя доступна только в режиме qc.")
        return [path.read_bytes()]
    if not path.is_dir():
        raise ValueError("Путь не найден.")
    return [
        p.read_bytes()
        for p in sorted(path.iterdir())
        if p.stem in ("1", "2", "3", "4", "5")
        and p.suffix.lower() in ("", ".edf")
        and p.is_file()
    ]


def main():
    parser = ArgumentParser(
        prog="python -m eeglab",
        description="Анализ ЭЭГ во время работы с таблицами Шульте",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train", help="Аудит, эксперименты и обучение")
    t.add_argument("root", type=Path)
    t.add_argument("--workbook", type=Path)
    t.add_argument("--output", type=Path, default=Path(".local"))
    t.add_argument("--permutations", type=int, default=1999)
    research = sub.add_parser(
        "benchmark", help="Вложенная проверка и дополнительные эксперименты"
    )
    research.add_argument("root", type=Path)
    research.add_argument("--output", type=Path, default=Path(".local"))
    experiment = sub.add_parser(
        "experimental", help="Исследовательское сравнение вкладов ЭЭГ, времени и пауз"
    )
    experiment.add_argument("paths", type=Path, nargs="+")
    experiment.add_argument(
        "--model", type=Path, default=Path(".local/experimental.json")
    )
    verification = sub.add_parser(
        "verify", help="Проверка фазы, коротких ЭЭГ, пар и связи с CAPS"
    )
    verification.add_argument("root", type=Path)
    verification.add_argument("--workbook", type=Path)
    verification.add_argument("--output", type=Path, default=Path(".local"))
    reference = sub.add_parser(
        "train-reference", help="Независимые клинические метки для одной ЭЭГ"
    )
    reference.add_argument("csv", type=Path)
    reference.add_argument("--output", type=Path, default=Path(".local"))
    for name in ("serve", "predict", "demo"):
        p = sub.add_parser(name)
        p.add_argument("--model", type=Path, default=Path(".local/model.json"))
        if name == "serve":
            p.add_argument("--port", type=int, default=0)
            p.add_argument("--open", action="store_true")
        else:
            p.add_argument(
                "--mode",
                choices=("visit", "pair", "first", "qc", "single", "reference"),
                default="visit",
            )
            if name == "predict":
                p.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args()
    if args.command == "verify":
        from .verification import run as verify

        print(
            json.dumps(
                verify(args.root, args.output, args.workbook),
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
        )
        return
    if args.command == "train-reference":
        from .reference import train_reference

        print(
            json.dumps(
                train_reference(args.csv, args.output),
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
        )
        return
    if args.command == "benchmark":
        from .followup import run

        result = run(args.root, args.output)
        print(
            json.dumps(
                {
                    key: result["exploratory"][key]["protocol_shape"]
                    for key in ("main", "main_pair")
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    if args.command == "experimental":
        from .followup import infer

        print(
            json.dumps(
                infer(args.paths, load_model(args.model)),
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
        )
        return
    if args.command == "train":
        from .study import run

        if args.permutations < 0:
            parser.error("Число перестановок не может быть отрицательным.")
        result = run(args.root, args.output, args.workbook, args.permutations)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    model = load_model(args.model)
    extras = {
        name: load_model(args.model.with_name(name + ".json"))
        for name in ("short", "experimental", "reference", "replay")
    }
    if args.command == "serve":
        from werkzeug.serving import make_server

        server = make_server("127.0.0.1", args.port, webapp(model, extras))
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"Локальный интерфейс {url}  •  Ctrl+C для остановки", flush=True)
        if args.open:
            webbrowser.open(url)
        server.serve_forever()
        return
    groups = (
        demo(args.mode)
        if args.command == "demo"
        else [inputs(p, args.mode) for p in args.paths]
    )
    numbers = None
    if args.mode in ("visit", "pair") and args.command == "predict":
        numbers = [
            [
                int(p.stem)
                for p in sorted(folder.iterdir())
                if p.stem in ("1", "2", "3", "4", "5")
                and p.suffix.lower() in ("", ".edf")
                and p.is_file()
            ]
            for folder in args.paths
        ]
    result = analyze(groups, model, args.mode, extras=extras, numbers=numbers)
    result["demo"] = args.command == "demo"
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        sys.exit(f"Ошибка обработки. {exc}")
