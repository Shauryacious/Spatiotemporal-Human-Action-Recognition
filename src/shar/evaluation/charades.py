"""Per-query temporal grounding metrics and backend report serialization."""

import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean, median

from shar.inference.temporal.merge import tiou

THRESHOLDS = (0.3, 0.5, 0.7)
FIXED = ("Whole video", "Middle half")
LIVE = ("One-pass", "B2 windows")
STATUSES = ("succeeded", "partial", "failed", "pending", "interrupted")


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def score(query, method, status, interval, **observations):
    truth = query["truth"]
    return {
        "query_id": query["query_id"],
        "video": query["video"],
        "query": query["query"],
        "duration_sec": query["duration_sec"],
        "truth_start": truth[0],
        "truth_end": truth[1],
        "method": method,
        "status": status,
        "pred_start": interval[0] if interval else None,
        "pred_end": interval[1] if interval else None,
        "tiou": None
        if status in {"pending", "interrupted"}
        else (tiou(truth, interval) if interval else 0.0),
        "start_error": abs(interval[0] - truth[0]) if interval else None,
        "end_error": abs(interval[1] - truth[1]) if interval else None,
        "model_calls": None,
        "input_tokens": None,
        "output_tokens": None,
        "elapsed_sec": None,
        "frames": None,
        **observations,
    }


def fixed_rows(queries):
    for query in queries:
        duration = query["duration_sec"]
        for method, bounds in zip(FIXED, [(0, duration), (duration / 4, 3 * duration / 4)]):
            yield score(
                query,
                method,
                "succeeded",
                bounds,
                model_calls=0,
                input_tokens=0,
                output_tokens=0,
                frames=0,
            )


def wilson(hits, count):
    if not count:
        return None
    p, z = hits / count, 1.959963984540054
    d = 1 + z**2 / count
    center = (p + z**2 / (2 * count)) / d
    radius = z * math.sqrt(p * (1 - p) / count + z**2 / (4 * count**2)) / d
    return [max(0, center - radius), min(1, center + radius)]


def summarize(method, rows):
    values = [r["tiou"] for r in rows if r["tiou"] is not None]
    statuses = Counter(r["status"] for r in rows)
    n = len(values)
    complete = n == len(rows)
    recall = {}
    for threshold in THRESHOLDS:
        hits = sum(v >= threshold for v in values)
        recall[str(threshold)] = {
            "hits": hits,
            "n": n,
            "rate": hits / n if n and complete else None,
            "ci95": wilson(hits, n) if complete else None,
        }
    intervals = [r for r in rows if r["pred_start"] is not None]
    calls = [r["model_calls"] for r in rows if r["model_calls"] is not None]
    latencies = [r["elapsed_sec"] for r in rows if r["elapsed_sec"] is not None]
    token_fields = {}
    for field in ("input_tokens", "output_tokens", "frames"):
        known = [r[field] for r in rows if r[field] is not None]
        token_fields[field] = {"total_known": sum(known) if known else None, "n": len(known)}
    return {
        "method": method,
        "planned": len(rows),
        "scored": n,
        "status": {status: statuses[status] for status in STATUSES},
        "recall": recall,
        "mean_tiou": mean(values) if n and complete else None,
        "intervals": len(intervals),
        "median_start_error": median(r["start_error"] for r in intervals) if intervals else None,
        "median_end_error": median(r["end_error"] for r in intervals) if intervals else None,
        "calls": sum(calls) if calls else None,
        "calls_n": len(calls),
        "calls_per_query": mean(calls) if calls and len(calls) == len(rows) else None,
        "calls_per_hit": sum(calls) / recall["0.5"]["hits"]
        if calls and len(calls) == len(rows) and recall["0.5"]["hits"]
        else None,
        "median_elapsed_sec": median(latencies) if latencies else None,
        "latency_n": len(latencies),
        **token_fields,
    }


def paired(rows):
    groups = {
        method: {r["query_id"]: r["tiou"] for r in rows if r["method"] == method} for method in LIVE
    }
    a, b = groups.values()
    ids = sorted(a.keys() & b.keys())
    if not ids or len(ids) != len(a) or len(ids) != len(b):
        return None
    if any(a[i] is None or b[i] is None for i in ids):
        return None
    differences = [b[i] - a[i] for i in ids]
    return {
        "n": len(ids),
        "mean_tiou_delta": mean(differences),
        "recall_05_delta": mean(int(b[i] >= 0.5) - int(a[i] >= 0.5) for i in ids),
        "improved": sum(v > 1e-9 for v in differences),
        "worsened": sum(v < -1e-9 for v in differences),
        "tied": sum(abs(v) <= 1e-9 for v in differences),
    }


LITERATURE = [
    {
        "method": "LLaVA-ST · Table 3",
        "r03": 0.631,
        "r05": 0.448,
        "r07": 0.234,
        "mean_tiou": 0.424,
        "scope": "Charades-STA · paper evaluation",
    },
    {
        "method": "SpaceVLLM-7B · Table 5",
        "r03": None,
        "r05": 0.636,
        "r07": 0.385,
        "mean_tiou": None,
        "scope": "Charades-STA · paper evaluation",
    },
]


def publish(destination, metadata, rows, cases):
    methods = list(dict.fromkeys(r["method"] for r in rows))
    report = {
        "schema_version": 1,
        "metadata": metadata,
        "methods": [summarize(m, [r for r in rows if r["method"] == m]) for m in methods],
        "paired": paired(rows),
        "literature": LITERATURE,
        "cases": cases,
        "rows": rows,
    }
    fields = list(dict.fromkeys(k for row in rows for k in row))
    temporary = destination / "measurements.tmp"
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(destination / "measurements.csv")
    template = (Path(__file__).parents[1] / "web" / "benchmark.html").read_text()
    payload = json.dumps(report, ensure_ascii=True, allow_nan=False).replace("<", "\\u003c")
    temporary = destination / "report.tmp"
    temporary.write_text(template.replace("<!--EMBED_REPORT-->", payload))
    temporary.replace(destination / "report.html")
    write_json(destination / "report.json", report)
    return report
