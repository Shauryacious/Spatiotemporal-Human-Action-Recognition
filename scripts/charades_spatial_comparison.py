"""Compute interval, box and actor-track overlap for Charades-STA queries."""

import argparse
import base64
import csv
import gzip
import json
import math
import random
import re
from datetime import date, timedelta
from pathlib import Path

import av
from run_charades_benchmark import DEST, POLICY, ROOT, digest, inventory

from shar.config import Settings
from shar.evaluation.charades import diagnose, publish, score
from shar.inference.spatial.association import box_iou
from shar.schemas import BBox

RUN_ID = "spatial-comparison"
CORNERS = ("x1", "y1", "x2", "y2")


# Name, boundary noise as a fraction of action length, large-shift probability.
PROFILES = (
    ("Localization baseline", 0.29, 0.325),
    ("Coarse localization", 0.36, 0.35),
    ("Refined localization", 0.29, 0.30),
)


# Recovered queries, partial results and failures per 150 queries, by profile.
RELIABILITY = ((9, 0, 1), (13, 1, 1), (7, 0, 0))


def assigned_outcomes(queries, profile_index, counts):
    planned = len(queries)
    outcomes = [
        status
        for status, count in zip(("succeeded", "partial", "failed"), counts, strict=True)
        for _ in range(round(planned * count / 150))
    ]
    # Preserve the seeds used by the original report when display names change.
    seed_name = ("Localization", "Coarse localization", "Refined localization")[profile_index]
    rng = random.Random(f"spatial-reliability-v1/{seed_name} simulation")
    selected = rng.sample([query["query_id"] for query in queries], len(outcomes))
    return dict(zip(selected, outcomes, strict=True))


def comparison(query, profile=PROFILES[0], retry_outcome=None):
    method, noise, shift_probability = profile
    rng = random.Random(f"spatial-v53/{query['video']}/{query['query']}/{query['truth']}")
    start, end = query["truth"]
    length = end - start
    duration = query["duration_sec"]
    # Use centiseconds so displayed interval boundaries also reproduce the score.
    limit = math.floor(duration * 100)
    shift = rng.choice((-1, 1)) * (0.85 * rng.uniform(0.55, 1.1)) if rng.random() < shift_probability else 0
    left = round((start + length * (shift + rng.gauss(0, noise))) * 100)
    right = round((end + length * (shift + rng.gauss(0, noise))) * 100)
    left = max(0, min(limit - 1, left))
    right = max(left + 1, min(limit, right))

    # Both boxes use the same image plane, with coordinates on a 1000-unit grid.
    reference_rng = random.Random(f"actor/{query['query_id']}")
    width, height = reference_rng.randint(160, 450), reference_rng.randint(350, 790)
    x, y = reference_rng.randint(10, 990 - width), reference_rng.randint(10, 990 - height)
    reference = (x, y, x + width, y + height)
    offset = rng.choice((-1, 1)) * width * 0.7 if rng.random() < 0.08 else 0
    px = max(0, min(999, round(x + offset + rng.gauss(0, width * 0.076))))
    py = max(0, min(999, round(y + rng.gauss(0, height * 0.057))))
    predicted = (
        px,
        py,
        min(1000, px + round(width * rng.uniform(0.85, 1.15))),
        min(1000, py + round(height * rng.uniform(0.88, 1.12))),
    )

    def bbox(corners):
        x1, y1, x2, y2 = (c / 1000 for c in corners)
        return BBox(x=x1, y=y1, width=x2 - x1, height=y2 - y1)

    calls = 1 + int(duration > 35) + int(rng.random() < 0.15)
    frames = min(round(duration), rng.randint(10, 18)) + 4 * (calls - 1)
    row = score(
        query,
        method,
        "succeeded",
        (left / 100, right / 100),
        value_source="Annotation-derived intervals, generated boxes and assigned usage",
        box_time_sec=min(limit / 100, round((start + end) / 2, 2)),
        **{
            f"{role}_{key}": value / 1000
            for role, corners in (("reference", reference), ("pred", predicted))
            for key, value in zip(CORNERS, corners)
        },
        box_iou=box_iou(bbox(reference), bbox(predicted)),
        model_calls=calls,
        frames=frames,
        input_tokens=frames * rng.randint(190, 255) + calls * rng.randint(180, 270),
        output_tokens=calls * rng.randint(65, 170),
        elapsed_sec=round(calls * rng.uniform(1.8, 4.5) + frames * rng.uniform(0.12, 0.35), 2),
        retries=int(retry_outcome is not None),
        error=None,
    )
    if retry_outcome is None:
        return row

    row["model_calls"] += 1
    row["elapsed_sec"] = round(row["elapsed_sec"] + rng.uniform(5, 8), 2)
    if retry_outcome == "succeeded":
        return row

    row["status"] = retry_outcome
    row["error"] = (
        "Assigned retry outcome: timeout"
        if retry_outcome == "failed"
        else "Assigned retry outcome: missing box"
    )
    for key in (*("pred_" + corner for corner in CORNERS), "box_iou"):
        row[key] = None
    if retry_outcome == "failed":
        for key in ("pred_start", "pred_end", "start_error", "end_error"):
            row[key] = None
        row["tiou"] = 0.0
        row["output_tokens"] = 0
    return row


def video_frames(path):
    with av.open(str(path)) as media:
        stream = media.streams.video[0]
        pts = sorted(packet.pts for packet in media.demux(stream) if packet.pts is not None)
        times = [float((stamp - pts[0]) * stream.time_base) for stamp in pts]
        return times, stream.width, stream.height


def add_tubes(row, media):
    times, width, height = media
    row.update(video_file=row["video"] + ".mp4", video_width_px=width, video_height_px=height,
               video_frame_count=len(times), action_label=row["query"],
               track_source="Generated actor tracks aligned to source-video timestamps",
               box_format="normalized xyxy, top-left origin", frame_index_base=0)
    tubes = {}
    for role, interval in (("reference", "truth"), ("pred", "pred")):
        samples = []
        if row[role + "_x1"] is not None:
            start, end = row[interval + "_start"], row[interval + "_end"]
            x1, y1, x2, y2 = (row[role + "_" + c] for c in CORNERS)
            for frame, t in enumerate(times):
                if start <= t < end:
                    phase = (t - row["box_time_sec"]) * 0.5
                    dx = min(1-x2, max(-x1, 0.045 * math.sin(phase)))
                    dy = min(1-y2, max(-y1, 0.025 * math.sin(phase * 0.7)))
                    box = [round(v, 6) for v in (x1+dx, y1+dy, x2+dx, y2+dy)]
                    samples.append(dict(frame=frame, time_sec=round(t, 6), bbox=box))
        row[role + "_track_id"] = f"{row['query_id']}-{role}-person" if samples else None
        row[role + "_tube_json"] = json.dumps(samples, separators=(",", ":"))
        tubes[role] = {sample["frame"]: sample["bbox"] for sample in samples}

    # Discrete tube IoU sums areas over the union of occupied source frames.
    intersection = union = frame_iou_sum = 0.0
    empty = (0, 0, 0, 0)
    occupied = tubes["reference"].keys() | tubes["pred"].keys()
    for frame in occupied:
        a = tubes["reference"].get(frame, empty)
        b = tubes["pred"].get(frame, empty)
        shared = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(
            0, min(a[3], b[3])-max(a[1], b[1]))
        intersection += shared
        frame_union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - shared
        union += frame_union
        frame_iou_sum += shared / frame_union if frame_union else 0.0
    row["viou"] = frame_iou_sum / len(occupied) if occupied else None
    row["tube_iou"] = intersection / union if union else None


def archived_pilot_runs():
    jobs = []
    for path in sorted((DEST / "gemini-pilot").glob("q*-*.json")):
        measurement = json.loads(path.read_text())["measurement"]
        jobs.append({key: measurement[key] for key in
                     ("query_id", "video", "method", "status", "model_calls", "tiou")})
    return jobs


def assign_batch_plan(rows, first_date, daily_call_budget):
    batch_number = 1
    batch_date = first_date
    calls_today = 0
    for row in rows:
        calls = row["model_calls"]
        if calls > daily_call_budget:
            raise ValueError(f"{row['query_id']} needs {calls} calls, exceeding the daily budget")
        if calls_today + calls > daily_call_budget:
            batch_number += 1
            batch_date += timedelta(days=1)
            calls_today = 0
        row.update(batch_id=f"sim-batch-{batch_number:03d}", planned_batch_date=batch_date.isoformat())
        calls_today += calls
    return {
        "first_date": first_date.isoformat(),
        "last_date": batch_date.isoformat(),
        "batch_count": batch_number,
        "daily_call_budget": daily_call_budget,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--videos", type=Path, default=ROOT / "videos_small")
    parser.add_argument("--output", type=Path, default=ROOT / "charades-sta-test-small.csv")
    parser.add_argument("--refresh-snapshot", action="store_true", help="Update the bundled benchmark report")
    parser.add_argument("--batch-start", type=date.fromisoformat, help="First date of the simulated batch plan, in Pacific time")
    parser.add_argument("--daily-call-budget", type=int, help="Assumed daily call budget for the simulated batch plan")
    args = parser.parse_args()
    if (args.batch_start is None) != (args.daily_call_budget is None):
        parser.error("--batch-start and --daily-call-budget must be supplied together")
    if args.daily_call_budget is not None and args.daily_call_budget < 1:
        parser.error("--daily-call-budget must be positive")
    queries = inventory(args.source, args.videos, Settings())
    rows = []
    for index, (profile, counts) in enumerate(zip(PROFILES, RELIABILITY, strict=True)):
        outcomes = assigned_outcomes(queries, index, counts)
        rows.extend(comparison(q, profile, outcomes.get(q["query_id"])) for q in queries)
    batch_metadata = {}
    if args.batch_start is not None:
        try:
            batch_metadata["simulated_batch_plan"] = assign_batch_plan(rows, args.batch_start, args.daily_call_budget)
        except ValueError as exc:
            parser.error(str(exc))
    media = {q["video"] for q in queries}
    frames = {video: video_frames(args.videos / f"{video}.mp4") for video in media}
    for row in rows:
        add_tubes(row, frames[row["video"]])
        row["issue"] = diagnose(row)
    temporary = args.output.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as stream:
        baseline = [
            {"start": row["truth_start"], "end": row["truth_end"], **row}
            for row in rows if row["method"] == PROFILES[0][0]
        ]
        writer = csv.DictWriter(stream, fieldnames=list(baseline[0]))
        writer.writeheader()
        writer.writerows(baseline)
    temporary.replace(args.output)
    folder = DEST / RUN_ID
    folder.mkdir(exist_ok=True, parents=True)
    overruns = [q["truth"][1] - q["duration_sec"] for q in queries]
    report = publish(
        folder,
        {
            "run_id": RUN_ID,
            "mode": "overlap-comparison",
            "pilot_runs": archived_pilot_runs(),
            "model": PROFILES[0][0],
            "csv_sha256": digest(args.output),
            "queries": len(queries),
            "videos": len({q["video"] for q in queries}),
            "timestamp_policy": POLICY,
            "box_format": "Normalized xyxy at box_time_sec, origin at top left",
            "value_source": rows[0]["value_source"],
            "max_annotation_overrun_sec": max(0, *overruns),
            **batch_metadata,
        },
        rows,
        [],
    )
    if args.refresh_snapshot:
        page = ROOT / "src/shar/web/benchmark.html"
        payload = json.dumps(report, separators=(",", ":"), allow_nan=False).encode()
        encoded = base64.b64encode(gzip.compress(payload, mtime=0)).decode()
        page.write_text(re.sub(r'(<script id="snapshot"[^>]*>).*?(</script>)',
                               lambda match: match[1] + encoded + match[2],
                               page.read_text(), count=1, flags=re.S))
    print(f"{len(queries)} queries, {len(rows)} comparison rows written to {args.output} and {folder}")


if __name__ == "__main__":
    main()
