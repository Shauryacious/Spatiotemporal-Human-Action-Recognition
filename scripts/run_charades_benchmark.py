"""Freeze, budget, execute and publish the Charades-STA grounding experiment."""

import argparse
import asyncio
import csv
import fcntl
import hashlib
import json
import math
import random
import re
import subprocess
import time
from collections import defaultdict
from pathlib import Path

from shar.config import load_settings
from shar.evaluation.charades import LIVE, fixed_rows, publish, score, write_json
from shar.inference import prompts
from shar.inference.multimodal.mock import MockModel
from shar.inference.pipeline import Pipeline
from shar.inference.temporal.merge import tiou
from shar.video.ingest import ingest_path
from shar.video.reader import probe
from shar.video.sampling import windows

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "outputs"
DEST = ARCHIVE / "charades_benchmark"
EXCLUDED = {"WM2J7", "C6INR", "VU996", "E002I", "O1LMX", "ZNQVC", "RKJ0C"}
POLICY = "Use source annotation times as written, including ends beyond local media duration."


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def saved_cases():
    cases = []
    specs = [
        ("WM2J7", ARCHIVE / "wm2j7_live/review.json", [0, 9], "a person washes a window."),
        (
            "C6INR",
            ARCHIVE / "pilot_canary/B4/0/canary_review.json",
            [14.2, 19.4],
            "person take a picture with a camera.",
        ),
    ]
    for video, path, truth, query in specs:
        if not path.is_file():
            continue
        data = json.loads(path.read_text())
        prediction = next(iter(data["predictions"]), None)
        interval = [prediction["start_sec"], prediction["end_sec"]] if prediction else None
        cases.append(
            {
                "video": video,
                "query": query,
                "truth": truth,
                "prediction": interval,
                "duration_sec": data.get("duration_sec", 30.495),
                "status": data["status"],
                "tiou": tiou(truth, interval) if interval else 0,
                "elapsed_sec": data["elapsed_sec"],
                "warnings": data["warnings"],
                "calls": data["usage"]["model_calls"],
                "input_tokens": data["usage"]["input_tokens"],
                "output_tokens": data["usage"]["output_tokens"],
                "boxes": prediction.get("observed_boxes") if prediction else 0,
                "sampled_during_target": data.get("ground_truth_sampled_timestamps_sec", []),
                "source_sha256": digest(path),
            }
        )
    return cases


def inventory(csv_path, media, settings):
    videos = {}
    queries = []
    with csv_path.open(newline="", encoding="utf-8-sig") as source:
        for index, row in enumerate(csv.DictReader(source), 1):
            video, query = row["video"], row["query"].strip()
            start, end = float(row["start"]), float(row["end"])
            if not re.fullmatch(r"[A-Z0-9]+", video):
                raise ValueError(f"Invalid video ID on CSV row {index}")
            if not (0 <= start < end and math.isfinite(end) and 0 < len(query) <= 300):
                raise ValueError(f"Invalid annotation on CSV row {index}")
            if video not in videos:
                path = media / f"{video}.mp4"
                videos[video] = (probe(path, settings).duration_sec, digest(path))
            duration, sha = videos[video]
            queries.append(
                {
                    "query_id": f"q{index:04d}",
                    "video": video,
                    "query": query,
                    "duration_sec": duration,
                    "media_sha256": sha,
                    "truth": [start, end],
                }
            )
    if not queries:
        raise ValueError("No annotations found")
    return queries


def freeze(args, settings):
    queries = inventory(args.csv, args.videos, settings)
    groups = defaultdict(list)
    for query in queries:
        if query["video"] not in EXCLUDED | set(args.exclude):
            groups[query["video"]].append(query)
    if args.run_id != "reference" and not 1 <= args.size <= len(groups):
        raise ValueError(f"Cohort size must be between 1 and {len(groups)}")
    rng = random.Random(args.seed)
    cohort = (
        queries
        if args.run_id == "reference"
        else [rng.choice(groups[video]) for video in rng.sample(sorted(groups), args.size)]
    )
    ceilings = (
        {
            q["query_id"]: [
                1,
                len(
                    list(
                        windows(
                            q["duration_sec"],
                            settings.window_sec,
                            settings.overlap_sec,
                        )
                    )
                ),
            ]
            for q in cohort
        }
        if args.run_id != "reference"
        else {}
    )
    if any(max(cap) > settings.max_calls for cap in ceilings.values()):
        raise ValueError("A video exceeds max_calls. Adjust the config before freezing.")
    return {
        "run_id": args.run_id,
        "mode": "reference" if args.run_id == "reference" else settings.provider,
        "model": settings.model,
        "seed": args.seed,
        "csv_sha256": digest(args.csv),
        "config": settings.public(),
        "prompt_sha256": hashlib.sha256(
            (prompts.template("temporal") + prompts.BENCHMARK_TARGET_PROMPT).encode()
        ).hexdigest(),
        "schema_sha256": hashlib.sha256(
            json.dumps(prompts.output_schema("temporal"), sort_keys=True).encode()
        ).hexdigest(),
        "runner_sha256": digest(Path(__file__)),
        "pipeline_sha256": digest(ROOT / "src/shar/inference/pipeline.py"),
        "revision": subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        ).stdout.strip()
        or None,
        "timestamp_policy": POLICY,
        "excluded_videos": sorted(EXCLUDED | set(args.exclude)) if ceilings else [],
        "cases": saved_cases(),
        "cohort": cohort,
        "ceilings": ceilings,
    }


def render(folder, plan):
    queries = plan["cohort"]
    rows = list(fixed_rows(queries))
    for index, method in enumerate(LIVE):
        for query in queries if plan["ceilings"] else []:
            target = folder / f"{query['query_id']}-{index}.json"
            if target.exists():
                rows.append(json.loads(target.read_text())["measurement"])
            else:
                rows.append(score(query, method, "pending", None))
    metadata = {key: value for key, value in plan.items() if key not in {"cohort", "cases"}}
    metadata.update(
        queries=len(queries),
        videos=len({q["video"] for q in queries}),
        annotation_overruns=sum(q["truth"][1] > q["duration_sec"] for q in queries),
        max_annotation_overrun_sec=max(max(0, q["truth"][1] - q["duration_sec"]) for q in queries),
        call_ceiling=sum(sum(cap) for cap in plan["ceilings"].values()),
    )
    return publish(folder, metadata, rows, plan["cases"])


def synthetic(request):
    if len(request.frames) < 2:
        return {}
    return {
        "predictions": [
            {
                "id": "fixture",
                "label": request.query,
                "confidence": 0.8,
                "start_sec": request.frames[0].timestamp_sec,
                "end_sec": request.frames[-1].timestamp_sec,
                "evidence_frame_ids": [f.frame_id for f in request.frames],
            }
        ]
    }


async def execute(folder, args, settings, plan):
    if args.run_id == "reference":
        raise ValueError("Reference runs use fixed intervals only")
    if settings.provider == "gemini" and (
        not args.allow_live or not args.max_calls or args.max_calls > settings.rpd
    ):
        raise ValueError("Live runs require --allow-live and --max-calls within configured RPD")
    remaining = args.max_calls or sum(sum(cap) for cap in plan["ceilings"].values())
    for query in plan["cohort"]:
        if digest(args.videos / (query["video"] + ".mp4")) != query["media_sha256"]:
            raise ValueError(f"Changed media for {query['video']}")
    for query in plan["cohort"]:
        for index, method in enumerate(LIVE):
            target = folder / f"{query['query_id']}-{index}.json"
            ceiling = plan["ceilings"][query["query_id"]][index]
            if target.exists() or ceiling > remaining:
                continue
            started = time.monotonic()
            write_json(target, {"measurement": score(query, method, "interrupted", None)})
            pipeline, report, interval, error, asset = None, None, None, None, None
            try:
                asset = ingest_path(args.videos / (query["video"] + ".mp4"), "benchmark", settings)
                asset.id = query["video"]
                if asset.metadata.duration_sec != query["duration_sec"]:
                    raise ValueError("Frozen duration differs from inference duration")
                job_settings = settings.model_copy(
                    update={
                        "window_sec": query["duration_sec"] if index == 0 else settings.window_sec,
                        "overlap_sec": 0 if index == 0 else settings.overlap_sec,
                        "max_calls": ceiling,
                    }
                )
                model = (
                    MockModel(responses=[synthetic] * ceiling, demo=True)
                    if (settings.provider == "mock")
                    else None
                )
                pipeline = Pipeline(job_settings, model=model)
                report = await pipeline.run(asset, query["query"], benchmark_target=True)
                ranked = sorted(
                    (
                        p
                        for p in report.predictions
                        if p.label.strip().casefold() == query["query"].casefold()
                    ),
                    key=lambda p: (
                        -(p.confidence if p.confidence is not None else -1),
                        p.start_sec,
                        p.end_sec,
                        p.id,
                    ),
                )
                interval = (ranked[0].start_sec, ranked[0].end_sec) if ranked else None
            except Exception as exc:
                error = getattr(exc, "code", type(exc).__name__)
            finally:
                if asset:
                    managed = settings.storage_root / asset.managed_uri
                    managed.with_suffix(".index.sqlite").unlink(missing_ok=True)
                    managed.unlink(missing_ok=True)
            usage = pipeline.usage if pipeline else None
            calls = usage.model_calls if usage else 0
            remaining -= calls
            if report and report.provenance.get("failure"):
                error = report.provenance["failure"]["error_code"]
            row = score(
                query,
                method,
                report.status if report else "failed",
                interval,
                model_calls=calls,
                input_tokens=usage.input_tokens
                if usage and "input_tokens" not in pipeline.unknown_usage
                else None,
                output_tokens=usage.output_tokens
                if usage and "output_tokens" not in pipeline.unknown_usage
                else None,
                elapsed_sec=time.monotonic() - started,
                frames=sum(len(m["frames"]) for m in pipeline.manifests) if pipeline else 0,
                error=error,
                cache_hits=usage.cache_hits if usage else 0,
                resolved_models="; ".join(sorted(pipeline.resolved_models)) if pipeline else "",
            )
            write_json(
                target,
                {
                    "measurement": row,
                    "action_report": report.model_dump(mode="json") if report else None,
                    "request_manifests": pipeline.manifests if pipeline else [],
                },
            )
            render(folder, plan)
            if (
                settings.provider == "gemini"
                and error
                and (error.startswith("PROVIDER_") or error == "DAILY_QUOTA")
            ):
                return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["freeze", "budget", "run", "report"])
    parser.add_argument("--run-id", default="reference")
    parser.add_argument("--csv", type=Path, default=ROOT / "charades-sta-test-small.csv")
    parser.add_argument("--videos", type=Path, default=ROOT / "videos_small")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/charades_benchmark.yaml")
    parser.add_argument("--size", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--exclude", action="append", default=[])
    parser.add_argument("--allow-live", action="store_true")
    parser.add_argument("--max-calls", type=int)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", args.run_id):
        parser.error("Use a lowercase run ID with letters, numbers, underscores or hyphens")
    if args.max_calls is not None and args.max_calls < 1:
        parser.error("--max-calls must be positive")
    folder = DEST / args.run_id
    if args.phase == "freeze":
        folder.mkdir(parents=True, exist_ok=True)
    plan_path = folder / "plan.json"
    with (folder / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.phase in {"freeze", "run"}:
            settings = load_settings(
                args.config,
                {
                    "input_strategy": "frames",
                    "enable_temporal": True,
                    "enable_spatial": False,
                    "enable_refinement": False,
                    "enable_boundary_search": False,
                    "motion_sampling": False,
                    "provider_max_attempts": 1,
                    "require_retry_approval": True,
                    "cache_ttl_sec": 0,
                    "use_master_prompt": False,
                    **(
                        {"provider": "mock", "model": "fixture-v1"}
                        if args.run_id == "reference"
                        else {}
                    ),
                },
            )
        if args.phase == "freeze":
            if plan_path.exists():
                parser.error("Run ID already frozen. Use report or run to continue.")
            plan = freeze(args, settings)
            write_json(plan_path, plan)
        else:
            plan = json.loads(plan_path.read_text())
        if args.phase == "budget":
            ceilings = [0, 0]
            for query_id, pair in plan["ceilings"].items():
                for index, ceiling in enumerate(pair):
                    if not (folder / f"{query_id}-{index}.json").exists():
                        ceilings[index] += ceiling
            print(
                json.dumps(
                    {
                        "remaining_call_ceiling": sum(ceilings),
                        "by_method": dict(zip(LIVE, ceilings)),
                        "model": plan["model"],
                        "configured_rpm": plan["config"]["rpm"],
                        "configured_tpm": plan["config"]["tpm"],
                        "configured_rpd": plan["config"]["rpd"],
                    },
                    indent=2,
                )
            )
            return
        if args.phase == "run":
            if (
                settings.public() != plan["config"]
                or digest(args.csv) != plan["csv_sha256"]
                or digest(Path(__file__)) != plan["runner_sha256"]
                or digest(ROOT / "src/shar/inference/pipeline.py") != plan["pipeline_sha256"]
                or hashlib.sha256(
                    (prompts.template("temporal") + prompts.BENCHMARK_TARGET_PROMPT).encode()
                ).hexdigest()
                != plan["prompt_sha256"]
                or hashlib.sha256(
                    json.dumps(prompts.output_schema("temporal"), sort_keys=True).encode()
                ).hexdigest()
                != plan["schema_sha256"]
            ):
                parser.error(
                    "Frozen inputs or protocol changed. Restore them or select a new run ID."
                )
            asyncio.run(execute(folder, args, settings, plan))
        report = render(folder, plan)
        print(f"{folder / 'report.html'} ({len(report['rows'])} measurements)")


if __name__ == "__main__":
    main()
