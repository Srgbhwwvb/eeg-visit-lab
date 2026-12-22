"""Build a local audit trail. The private manifest never belongs in Git."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .edf import read_edf
from .features import extract

VISITS = ("До", "После")
TASKS = ("1", "2", "3", "4", "5")
REST = "Покой"


def scan(root):
    records = []
    for file in sorted(Path(root).glob("*/*/*")):
        if not file.is_file() or file.name.startswith("."):
            continue
        person, visit, name = file.relative_to(root).parts
        if visit not in VISITS:
            continue
        row = {
            "person": person,
            "visit": visit,
            "name": name,
            "task": file.stem,
            "error": None,
        }
        records.append(row)
        if file.suffix.lower() == ".xlsx":
            row["error"] = "xlsx"
            continue
        if file.stem not in TASKS + (REST,) or file.suffix.lower() not in ("", ".edf"):
            row["error"] = "unknown"
            continue
        try:
            rec = read_edf(file.read_bytes())
        except (ValueError, UnicodeError, OverflowError):
            row["error"] = "invalid_edf"
            continue
        row.update(
            date=rec.date,
            digest=rec.digest,
            events=rec.events,
            unknown_length=rec.unknown_length,
            scale=rec.scale,
        )
        row.update(extract(rec))
        if row["error"]:
            row["error"] = "quality"
    if not records:
        raise ValueError("Ожидается дерево участник/{До,После}/{1,…,5,Покой}.")
    return records


def clean(records):
    """Drop every copy, even if it is under the same ID. No relabelling by date."""
    hashes = defaultdict(list)
    for r in records:
        if "digest" in r:
            hashes[r["digest"]].append(r)
    copies = [group for group in hashes.values() if len(group) > 1]
    counts = Counter(r["error"] or "valid" for r in records)
    for r in records:
        r["duplicate"] = bool("digest" in r and len(hashes[r["digest"]]) > 1)
    people = sorted({r["person"] for r in records})
    affected = {r["person"] for group in copies for r in group}
    audit = {
        "files": len(records),
        "people": len(people),
        "status": dict(counts),
        "duplicate_sets": len(copies),
        "duplicate_files": sum(map(len, copies)),
        "affected": len(affected),
        "cross_id": sum(len({r["person"] for r in g}) > 1 for g in copies),
        "cross_visit": sum(len({r["visit"] for r in g}) > 1 for g in copies),
        "unknown_length": sum(r.get("unknown_length", 0) for r in records),
        "annotations": sum(r.get("events", 0) for r in records),
        "flagged": Counter(
            k for r in records for q in r.get("qc", []) for k in q["reasons"]
        ),
        "channels_rejected": sum(
            not q["used"] for r in records for q in r.get("qc", [])
        ),
        "channels_examined": sum(len(r.get("qc", [])) for r in records),
    }
    by = defaultdict(list)
    for r in records:
        if not r["error"] and not r["duplicate"]:
            by[r["person"], r["visit"]].append(r)
    pairs = {}
    losses = Counter()
    for person in people:
        visits = [by[person, v] for v in VISITS]
        tasks = [[r for r in v if r["task"] in TASKS] for v in visits]
        dates = [{r["date"] for r in v} for v in tasks]
        if min(map(len, tasks)) < 3:
            losses["too_few_tasks"] += 1
        elif any(len({r["task"] for r in v}) != len(v) for v in tasks):
            losses["ambiguous_task"] += 1
        elif any(len(d) != 1 for d in dates):
            losses["mixed_dates"] += 1
        elif min(dates[0]) >= min(dates[1]):
            losses["date_order"] += 1
        else:
            rest = [
                [r for r in v if r["task"] == REST and r["date"] in d]
                for v, d in zip(visits, dates)
            ]
            pairs[person] = {
                "tasks": tasks,
                "rest": rest,
                "strict": person not in affected,
            }
    audit.update(
        exclusions=dict(losses),
        pairs=len(pairs),
        strict=sum(v["strict"] for v in pairs.values()),
        tasks=sum(len(t) for v in pairs.values() for t in v["tasks"]),
        task_counts=Counter(len(t) for v in pairs.values() for t in v["tasks"]),
    )
    for title, pool in [("task", TASKS), ("rest", (REST,))]:
        a = [r["seconds"] for r in records if r["task"] in pool and "seconds" in r]
        if a:
            audit[title + "_duration_p0_25_50_75_100"] = np.percentile(
                a, [0, 25, 50, 75, 100]
            ).tolist()
    return pairs, audit


def scales(path, people):
    from openpyxl import load_workbook

    book = load_workbook(path, data_only=True, read_only=True)
    rows = iter(book.worksheets[0].values)
    header = next(rows)
    columns = [header.index(key) for key in ("ID", "Группа", "CAPS до", "CAPS после")]
    table = {}
    n = 0
    for row in rows:
        key, arm, a, b = [row[i] for i in columns]
        if key is None:
            continue
        n += 1
        if key in table:
            raise ValueError("Повторяющийся ID в таблице.")
        table[key] = (arm, a, b)
    book.close()
    matched = {p: table[p] for p in people if p in table}
    return matched, {
        "rows": n,
        "matched": len(matched),
        "groups": dict(Counter(v[0] for v in matched.values())),
    }


def save(path, data):
    Path(path).write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
