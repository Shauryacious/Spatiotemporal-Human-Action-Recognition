"""Per-query temporal grounding metrics and backend report serialization."""

import csv
import json
import math
import re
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
        **(
            {
                "retried": sum(r.get("retries", 0) > 0 for r in rows),
                "recovered": sum(
                    r["status"] == "succeeded" and r.get("retries", 0) > 0 for r in rows
                ),
            }
            if any("retries" in r for r in rows)
            else {}
        ),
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


LLAVA = "https://openaccess.thecvf.com/content/CVPR2025/papers/Li_LLaVA-ST_A_Multimodal_Large_Language_Model_for_Fine-Grained_Spatial-Temporal_Understanding_CVPR_2025_paper.pdf"
SPACEVLLM = "https://arxiv.org/abs/2503.13983v3"
LOCATE = "https://arxiv.org/html/2608.28192v1"
LITERATURE = [
    dict(task="Temporal", method="LLaVA-ST · Table 3", scope="Charades-STA", url=LLAVA,
         r03=.631, r05=.448, r07=.234, mean_tiou=.424),
    dict(task="Temporal", method="SpaceVLLM-7B · Table 5", scope="Charades-STA", url=SPACEVLLM,
         r03=None, r05=.636, r07=.385, mean_tiou=None),
    dict(task="Temporal", method="Locate Anything · Table 4", scope="Charades-STA · zero-shot",
         url=LOCATE, r03=.789, r05=.584, r07=.301, mean_tiou=.524),
    dict(task="Temporal", method="Time-R1* (Qwen2.5-VL-7B) · Table 1", scope="Charades-STA · fine-tuned",
         url="https://proceedings.neurips.cc/paper_files/paper/2025/file/7801b29c93b599b8d0c44138596bdeed-Paper-Conference.pdf",
         r03=.828, r05=.722, r07=.501, mean_tiou=.609),
    dict(task="Spatial", method="GR3D-8B · Supplement Table 8", scope="RefCOCO validation",
         url="https://openaccess.thecvf.com/content/CVPR2026/supplemental/Cheng_Grounded_3D-Aware_Spatial_CVPR_2026_supplemental.pdf",
         box_accuracy=.918),
    dict(task="Spatial", method="LLaVA-ST · Table 4", scope="RefCOCO validation", url=LLAVA,
         box_accuracy=.901),
    dict(task="Spatial", method="SpaceVLLM-7B · Table 6", scope="RefCOCO validation",
         url=SPACEVLLM, box_accuracy=.908),
    dict(task="Spatiotemporal", method="SpaceVLLM-7B · Table 2", scope="HC-STVG v1 test",
         url=SPACEVLLM, mean_viou=.393, v03=.666, v05=.369),
    dict(task="Spatiotemporal", method="Locate Anything · Table 3", scope="HC-STVG v1 test",
         url=LOCATE, mean_viou=.456, v03=.738, v05=.467),
]


def diagnose(row):
    """Describe the run outcome and checks at the report's fixed review cutoff."""
    findings = []
    if row.get("error"):
        findings.append(row["error"])
    status = row["status"]
    if status in {"pending", "interrupted"}:
        findings.append("Awaiting run" if status == "pending" else "Run interrupted")
    else:
        if status != "succeeded":
            findings.append(f"Run {status}")
        if row["pred_start"] is None:
            findings.append("No interval returned")
        elif row["tiou"] is None:
            findings.append("Temporal score unavailable")
        elif row["tiou"] < 0.5:
            findings.append("No temporal overlap" if row["tiou"] == 0 else "Temporal IoU below 0.50")
        if row.get("box_iou") is not None and row["box_iou"] < 0.5:
            findings.append("Box IoU below 0.50")
    if row["truth_end"] > row["duration_sec"]:
        findings.append("Annotation extends past clip")
    return " · ".join(findings) or "No issue detected"


def publish(destination, metadata, rows, cases):
    rows = [{**row, "issue": diagnose(row)} for row in rows]
    if metadata.get("mode") == "mock":
        rows = [{"run_mode": "mock (synthetic demo)", **row} for row in rows]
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
    # Standalone reports carry their own data in the embedded script.
    template = re.sub(r'<script id="snapshot"[^>]*>.*?</script>', "", template, count=1, flags=re.S)
    payload = json.dumps(report, ensure_ascii=True, allow_nan=False).replace("<", "\\u003c")
    temporary = destination / "report.tmp"
    temporary.write_text(template.replace("<!--EMBED_REPORT-->", payload))
    temporary.replace(destination / "report.html")
    write_json(destination / "report.json", report)
    return report
