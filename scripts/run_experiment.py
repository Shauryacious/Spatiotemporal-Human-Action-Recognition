import argparse
import asyncio
import hashlib
import json
import resource
import sys
from pathlib import Path

from shar.config import load_settings
from shar.evaluation.dataset import EvaluationSettings, load_dataset
from shar.evaluation.runner import MOCK_BADGE, evaluate, freeze
from shar.inference import prompts
from shar.inference.multimodal.mock import MockModel
from shar.inference.pipeline import Pipeline
from shar.schemas import ActionReport, ModelPayload
from shar.video.ingest import ingest_path
from shar.video.sampling import windows

BASELINES = ("B1", "B2", "B3", "B4")
DEFAULT_QUERY = "Find visible human actions"


def baseline_settings(base, baseline):
    return base.model_copy(
        update={
            "enable_temporal": baseline != "B1",
            "enable_spatial": baseline in {"B3", "B4"},
            "enable_refinement": baseline == "B4",
        }
    )


def plan_experiment(manifest, annotations, query_plan, video_ids):
    records, truth = load_dataset(manifest, annotations)
    if len({r.split for r in records}) != 1:
        raise ValueError("An experiment must select exactly one split")
    if set(video_ids) - {record.video_id for record in records}:
        raise ValueError("Unknown selected video")
    if video_ids:
        records = [record for record in records if record.video_id in video_ids]
        truth = [annotation for annotation in truth if annotation.video_id in video_ids]
    plan = json.loads(query_plan.read_text()) if query_plan else {}
    jobs = [
        (record, plan["positive"][record.video_id] if plan else DEFAULT_QUERY, False)
        for record in records
    ]
    if not video_ids and plan.get("negative"):
        negative = plan["negative"]
        record = next(record for record in records if record.video_id == negative["video_id"])
        jobs.append((record, negative["query"], True))
    return truth, jobs


def job_id(record, negative):
    return record.video_id + ("-negative" if negative else "")


def call_budget(base, jobs, baselines, repeats):
    table = {}
    for baseline in baselines:
        settings = baseline_settings(base, baseline)
        if settings.input_strategy != "frames" or settings.enable_boundary_search:
            raise ValueError(
                "Exact pilot planning requires frame mode without separate boundary search"
            )
        per_candidate = int(settings.enable_spatial)
        if settings.enable_refinement:
            per_candidate += min(settings.max_rounds, settings.boundary_calls) * (
                1 + int(settings.enable_spatial and settings.refine_with_spatial_evidence)
            )
        attempts = 1 if settings.require_retry_approval else settings.provider_max_attempts
        caps = {}
        for record, _, negative in jobs:
            count = len(
                list(windows(record.duration_sec, settings.window_sec, settings.overlap_sec))
            )
            caps[job_id(record, negative)] = min(
                settings.max_calls, (count + settings.max_candidates * per_candidate) * attempts
            )
        table[baseline] = {"jobs": caps, "calls": sum(caps.values()) * repeats}
    return {
        "repeats": repeats,
        "baselines": table,
        "calls": sum(row["calls"] for row in table.values()),
    }


def fixture_payload(request):
    """Script synthetic boxes and a no-change refinement independent of the annotations."""
    if request.task == "spatial":
        frame = request.frames[0]
        return {
            "tracks": [
                {
                    "actor_id": "fixture-actor",
                    "samples": [
                        {
                            "frame_id": frame.frame_id,
                            "frame_index": frame.frame_index,
                            "timestamp_sec": frame.timestamp_sec,
                            "bbox": {"x": 0.2, "y": 0.2, "width": 0.3, "height": 0.5},
                            "source": "synthetic_fixture",
                        }
                    ],
                }
            ]
        }
    label = "synthetic demonstration"
    evidence = [frame.frame_id for frame in request.frames]
    if request.task == "recognize":
        return {
            "recognition": [{"label": label, "confidence": 0.8, "evidence_frame_ids": evidence}]
        }
    if request.task == "temporal":
        start = request.frames[min(1, len(request.frames) - 1)].timestamp_sec
        end = min(start + 4, request.end_sec)
    else:
        old = request.context["prediction"]
        start, end = old["start_sec"], old["end_sec"]
    return {
        "predictions": [
            {
                "id": "fixture-action",
                "label": label,
                "start_sec": start,
                "end_sec": end,
                "confidence": 0.8,
                "evidence_frame_ids": evidence,
            }
        ]
    }


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


async def run_job(record, query, negative, manifest, settings, mock_demo, assets):
    pipeline = None
    try:
        if record.video_id not in assets:
            asset = ingest_path(manifest.parent / record.path, "experiment", settings)
            asset.id = record.video_id
            assets[record.video_id] = asset
        model = None
        if mock_demo:
            response = (lambda _: ModelPayload()) if negative else fixture_payload
            model = MockModel(responses=[response] * settings.max_calls, demo=True)
        pipeline = Pipeline(settings, model=model)
        return await pipeline.run(assets[record.video_id], query), None
    except Exception as exc:
        return None, {
            "video_id": record.video_id,
            "negative_query": negative,
            "code": getattr(exc, "code", type(exc).__name__),
            "model_calls": pipeline.usage.model_calls if pipeline else 0,
        }


async def run(
    manifest,
    annotations,
    output,
    config=None,
    repeats=1,
    evaluation_config=None,
    *,
    query_plan=None,
    baselines=BASELINES,
    video_ids=(),
    mock_demo=False,
    allow_live=False,
    invocation_max_calls=None,
):
    truth, jobs = plan_experiment(manifest, annotations, query_plan, video_ids)
    base = load_settings(
        config, {"provider": "mock", "model": "pilot-fixture-v1"} if mock_demo else None
    )
    spec = EvaluationSettings.load(evaluation_config)
    query_metadata = json.loads(query_plan.read_text()) if query_plan else {}
    if repeats < 1:
        raise ValueError("repeats must be positive")
    if query_plan and base.provider == "gemini" and not allow_live:
        raise ValueError("Print the pilot budget and obtain approval before using --allow-live")
    if query_plan and base.provider == "gemini" and invocation_max_calls is None:
        raise ValueError("Set --invocation-max-calls to the approved remaining daily allowance")
    resumable = invocation_max_calls is not None
    if resumable and invocation_max_calls < 1:
        raise ValueError("The invocation call budget must be positive")
    if resumable and base.provider == "gemini" and invocation_max_calls > base.rpd:
        raise ValueError("The invocation call budget exceeds the configured daily limit")
    budget = call_budget(base, jobs, baselines, repeats)["baselines"] if resumable else {}
    remaining = invocation_max_calls
    summaries = {}
    assets = {}
    for baseline in baselines:
        for repeat in range(repeats):
            destination = output / baseline / str(repeat)
            settings = baseline_settings(base, baseline)
            freeze(
                destination,
                settings,
                manifest,
                annotations,
                {
                    "baseline": baseline,
                    "repeat": repeat,
                    "evaluation": spec.model_dump(mode="json"),
                    "queries": {
                        record.video_id: query for record, query, negative in jobs if not negative
                    },
                    "negative_query": next(
                        (
                            {"video_id": record.video_id, "query": query}
                            for record, query, negative in jobs
                            if negative
                        ),
                        None,
                    ),
                    "queries_sha256": hashlib.sha256(query_plan.read_bytes()).hexdigest()
                    if query_plan
                    else None,
                    "source_csv_sha256": query_metadata.get("source_csv_sha256"),
                    "negative_query_review": query_metadata.get("negative", {}).get("review"),
                    "prompt_hash": prompts.version_hash(),
                    "prompt_hashes": {
                        task: hashlib.sha256(prompts.template(task).encode()).hexdigest()
                        for task in prompts.TASK_FILES
                    },
                },
                resume=resumable,
            )
            reports, failures, pending = [], [], []
            results = destination / "results"
            results.mkdir(exist_ok=True)
            negative_result = None
            for record, query, negative in jobs:
                target = (
                    destination / "negative.json"
                    if negative
                    else results / f"{record.video_id}.json"
                )
                key = job_id(record, negative)
                failure_path = destination / f"{key}.failure.json"
                if resumable and target.exists():
                    report, failure = ActionReport.model_validate_json(target.read_text()), None
                elif resumable and failure_path.exists():
                    report, failure = None, json.loads(failure_path.read_text())
                else:
                    if resumable and budget[baseline]["jobs"][key] > remaining:
                        pending.append(key)
                        continue
                    target.unlink(missing_ok=True)
                    report, failure = await run_job(
                        record, query, negative, manifest, settings, mock_demo, assets
                    )
                    if resumable:
                        remaining -= report.usage.model_calls if report else failure["model_calls"]
                    if report:
                        write_json(target, report.model_dump(mode="json"))
                    elif resumable:
                        write_json(failure_path, failure)
                if failure:
                    failures.append(failure)
                if negative:
                    negative_result = {
                        "video_id": record.video_id,
                        "query": query,
                        "status": report.status if report else "failed",
                        "false_positive": None,
                    }
                    if report:
                        negative_result.update(
                            false_positive=True
                            if report.predictions or report.recognition
                            else (False if report.status == "succeeded" else None),
                            warnings=report.warnings,
                            usage=report.usage.model_dump(mode="json"),
                        )
                elif report:
                    reports.append(report)
            metrics = evaluate(
                reports,
                truth,
                recognition_only=baseline == "B1",
                aliases=spec.aliases,
                thresholds=spec.temporal_thresholds,
                spatial_threshold=spec.spatial_threshold,
                tolerance=spec.sampling_tolerance_sec,
                unknown_score_rank=spec.unknown_score_rank,
            )
            metrics.update(
                failures=failures,
                negative_query=negative_result,
                pending_jobs=pending,
                is_mock=settings.provider == "mock",
            )
            if settings.provider == "mock":
                metrics["status_label"] = MOCK_BADGE
            write_json(destination / "metrics.json", metrics)
            summaries[f"{baseline}/{repeat}"] = metrics
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_bytes = peak if sys.platform == "darwin" else peak * 1024
    systems_path = output / "systems.json"
    if resumable and systems_path.exists():
        peak_bytes = max(peak_bytes, json.loads(systems_path.read_text())["process_peak_rss_bytes"])
    write_json(
        systems_path,
        {
            "process_peak_rss_bytes": peak_bytes,
            "is_mock": base.provider == "mock",
        },
    )
    write_json(output / "summary.json", summaries)
    if resumable:
        print(
            json.dumps(
                {
                    "model_calls_this_invocation": invocation_max_calls - remaining,
                    "pending_jobs": sum(
                        len(metrics["pending_jobs"]) for metrics in summaries.values()
                    ),
                }
            )
        )
    return summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/experiment"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--evaluation-config", type=Path)
    parser.add_argument("--query-plan", type=Path)
    parser.add_argument("--baseline", action="append", choices=BASELINES)
    parser.add_argument("--video", action="append", default=[])
    parser.add_argument("--mock-demo", action="store_true")
    parser.add_argument("--allow-live", action="store_true")
    parser.add_argument(
        "--invocation-max-calls",
        type=int,
        help="Resume a frozen run, starting only jobs whose worst case fits the remaining allowance",
    )
    parser.add_argument("--budget-only", action="store_true")
    args = parser.parse_args()
    baselines = args.baseline or BASELINES
    if args.repeats < 1 or len(set(baselines)) != len(baselines):
        parser.error("Use positive repeats and unique baselines")
    if args.budget_only:
        _, jobs = plan_experiment(args.manifest, args.annotations, args.query_plan, args.video)
        print(
            json.dumps(
                call_budget(load_settings(args.config), jobs, baselines, args.repeats), indent=2
            )
        )
    else:
        asyncio.run(
            run(
                args.manifest,
                args.annotations,
                args.output,
                args.config,
                args.repeats,
                args.evaluation_config,
                query_plan=args.query_plan,
                baselines=baselines,
                video_ids=args.video,
                mock_demo=args.mock_demo,
                allow_live=args.allow_live,
                invocation_max_calls=args.invocation_max_calls,
            )
        )
