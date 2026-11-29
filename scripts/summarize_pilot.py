"""Export the frozen Charades-STA pilot to JSON, Markdown, charts and print reports."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from shar.evaluation.dataset import Annotation, DatasetVideo, read_jsonl
from shar.evaluation.matching import temporal_matches
from shar.evaluation.runner import MOCK_BADGE, read_reports
from shar.inference.temporal.merge import tiou

if __package__:
    from .pilot_report import case_rows, export_reports
else:
    from pilot_report import case_rows, export_reports

BASELINE_NAMES = {
    "B1": "Recognition",
    "B2": "Temporal proposals",
    "B3": "Spatial pass",
    "B4": "One refinement round",
}
RELATED_WORK = [
    [
        "OV-STAD · CVIU 2026",
        "Dedicated training; GPU-hours unverified",
        "Novel action classes",
        "Unreported",
        "Unreported",
        "https://doi.org/10.1016/j.cviu.2026.104825",
    ],
    [
        "LLaVA-ST · CVPR 2025",
        "Progressive training; GPU-hours unverified",
        "Language-conditioned video grounding",
        "Unreported",
        "Unreported",
        "https://openaccess.thecvf.com/content/CVPR2025/html/Li_LLaVA-ST_A_Multimodal_Large_Language_Model_for_Fine-Grained_Spatial-Temporal_Understanding_CVPR_2025_paper.html",
    ],
    [
        "SpaceVLLM · 2025 preprint",
        "Dedicated training; GPU-hours unverified",
        "Language-conditioned video grounding",
        "Unreported",
        "Unreported",
        "https://arxiv.org/abs/2503.13983",
    ],
    [
        "SHAR",
        "0 project training GPU-hours; hosted pretraining excluded",
        "Free-text action queries",
        "Schema and frame evidence checks",
        "Bounded webcam / RTSP pipeline",
        None,
    ],
]
LIMITATIONS = [
    "This six-video subset uses supplied sentence intervals. Candidate sentences are grouped "
    "per clip, with exact-label matching and a frozen empty alias map. A paraphrase is a miss "
    "under this diagnostic. These are project-defined metrics for the pilot.",
    "The negative probe is a single visually screened query pair. Any emitted action on that "
    "single-action query counts as a false positive. An empty partial or failed run is inconclusive.",
    "Localization paradox: observed-box counts and agreement on selected frames can look strong "
    "while actions or actors are missed. Include failed windows and unlocalized predictions; "
    "the pilot supplies no reviewed actor boxes for spatial or joint accuracy.",
    "Boundary MAE uses matched events at tIoU ≥ 0.50. Low MAE can coexist with many misses. "
    "The report retains misses, partial windows, and invalid stage outputs.",
    "Clip selection favors distinct, in-range annotations. Hosted-model exposure to the public "
    "benchmark and transfer rights for these local copies remain unverified.",
]


def read_json(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def system_metrics(reports):
    if not reports:
        return {}
    elapsed = [r.provenance["elapsed_sec"] for r in reports]
    stages = {"recognize": [], "temporal": [], "refine": [], "spatial": [], "other": []}
    for report, total in zip(reports, elapsed, strict=True):
        timing = report.provenance.get("request_stage_sec")
        if timing is not None:
            for stage in ("recognize", "temporal", "refine", "spatial"):
                stages[stage].append(timing.get(stage, 0))
            stages["other"].append(max(0, total - sum(timing.values())))
    minutes = sum(r.video.duration_sec for r in reports) / 60
    calls = sum(r.usage.model_calls for r in reports)
    known_tokens = [
        r.usage.input_tokens + r.usage.output_tokens
        for r in reports
        if r.usage.input_tokens is not None and r.usage.output_tokens is not None
    ]
    return {
        "avg_latency_sec": mean(elapsed),
        "stage_mean_sec": {
            stage: mean(values) if len(values) == len(reports) else None
            for stage, values in stages.items()
        },
        "model_calls": calls,
        "cache_hits": sum(r.usage.cache_hits for r in reports),
        "calls_per_video_min": calls / minutes,
        "tokens_per_video_min": sum(known_tokens) / minutes
        if len(known_tokens) == len(reports)
        else None,
        "videos_with_known_tokens": len(known_tokens),
        "evaluated_video_minutes": minutes,
    }


def per_video(records, reports, truth, aliases, baseline):
    by_id = {r.video_id: r for r in reports}
    result = []
    for record in records:
        video_id = record.video_id
        report = by_id.get(video_id)
        gt = truth[video_id]
        predictions = []
        recognized = set()
        match_ids = {}
        ground_truth = [p.model_dump(mode="json") for p in gt.actions]
        if report:
            tracks = {track.actor_id: track for track in report.tracks}
            recognized = {item.label for item in report.recognition}
            mapped = [
                p.model_copy(update={"label": aliases.get(p.label, p.label)})
                for p in report.predictions
            ]
            for target, entry in zip(gt.actions, ground_truth, strict=True):
                entry["best_tiou"] = max((tiou(p, target) for p in mapped), default=None)
            for label in {p.label for p in gt.actions}:
                for pred, target, _ in temporal_matches(
                    [(video_id, p) for p in mapped if p.label == label],
                    [(video_id, p) for p in gt.actions if p.label == label],
                    0.5,
                ):
                    if target is not None:
                        match_ids[pred.id] = target.id
            for p in report.predictions:
                same_label = [
                    target for target in gt.actions if target.label == aliases.get(p.label, p.label)
                ]
                predictions.append(
                    {
                        "label": p.label,
                        "start_sec": p.start_sec,
                        "end_sec": p.end_sec,
                        "confidence": p.confidence,
                        "spatial_status": p.spatial_status,
                        "observed_boxes": sum(
                            sample.observed
                            for actor in p.actor_ids
                            for sample in tracks[actor].samples
                            if p.start_sec <= sample.timestamp_sec < p.end_sec
                        ),
                        "best_tiou": max((tiou(p, target) for target in gt.actions), default=None),
                        "best_label_matched_tiou": max(
                            (tiou(p, target) for target in same_label), default=None
                        ),
                        "matched_gt_id": match_ids.get(p.id),
                    }
                )
        actual_labels = {aliases.get(label, label) for label in recognized}
        actual_labels.update(aliases.get(p["label"], p["label"]) for p in predictions)
        expected_labels = {p.label for p in gt.actions} | set(gt.labels)
        missed = (
            [p for p in gt.actions if p.id not in match_ids.values()] if baseline != "B1" else []
        )
        result.append(
            {
                "video_id": video_id,
                "duration_sec": record.duration_sec,
                "sha256": record.sha256,
                "status": report.status if report else "missing",
                "ground_truth": ground_truth,
                "predictions": predictions,
                "recognition": sorted(recognized),
                "recognition_missed_labels": sorted(expected_labels - actual_labels),
                "recognition_extra_labels": sorted(actual_labels - expected_labels),
                "missed_temporal": [
                    {"label": p.label, "start_sec": p.start_sec, "end_sec": p.end_sec}
                    for p in missed
                ],
                "warnings": report.warnings if report else [],
                "coverage": report.coverage.model_dump(mode="json") if report else None,
                "usage": report.usage.model_dump(mode="json") if report else None,
                "latency_sec": report.provenance["elapsed_sec"] if report else None,
                "revisions": report.revisions if report else [],
                "provider_failure": report.provenance.get("failure") if report else None,
            }
        )
    return result


def collect(experiment, manifest, annotations, profile):
    records = read_jsonl(manifest, DatasetVideo)
    truth = {row.video_id: row for row in read_jsonl(annotations, Annotation)}
    manifest_hash, annotations_hash = digest(manifest), digest(annotations)
    repeats = {}
    providers, models, resolved = set(), set(), set()
    for key in read_json(experiment / "summary.json"):
        baseline, repeat = key.split("/")
        folder = experiment / baseline / repeat
        frozen = read_json(folder / "manifest.json")
        if (frozen["manifest_sha256"], frozen["annotations_sha256"]) != (
            manifest_hash,
            annotations_hash,
        ):
            raise ValueError(f"Frozen dataset differs in {key}")
        metrics = read_json(folder / "metrics.json")
        if metrics.get("pending_jobs"):
            raise ValueError(
                f"Finish the scheduled jobs in {key} before publishing a pilot summary"
            )
        cli_eval = read_json(folder / "evaluate.json")
        if any(metrics.get(field) != value for field, value in cli_eval.items()):
            raise ValueError(f"Independent CLI evaluation differs in {key}")
        reports = read_reports(folder / "results")
        provider, model = (frozen["config"][field] for field in ("provider", "model"))
        providers.add(provider)
        models.add(model)
        negative_file = folder / "negative.json"
        all_reports = reports.copy()
        if negative_file.exists():
            from shar.schemas import ActionReport

            all_reports.append(ActionReport.model_validate_json(negative_file.read_text()))
        for report in all_reports:
            provenance = report.provenance
            for field, value in (
                ("provider", provider),
                ("model", model),
                ("config_hash", frozen["config_hash"]),
                ("prompt_version", frozen["prompt_hash"]),
            ):
                if provenance.get(field) != value:
                    raise ValueError(f"Inconsistent {field} in {key}/{report.video_id}")
            resolved.update(provenance["resolved_models"])
        if set(frozen["queries"]) != set(truth):
            raise ValueError(f"{key} does not contain the full pilot query plan")
        temporal = (cli_eval["temporal"] or {}).get("thresholds", {})
        aps = [temporal.get(threshold, {}).get("mAP") for threshold in ("0.3", "0.5", "0.75")]
        neg = metrics["negative_query"]
        repeats[key] = {
            "baseline": baseline,
            "repeat": int(repeat),
            "description": BASELINE_NAMES[baseline],
            "evaluation": cli_eval,
            "recognition_f1": cli_eval["recognition"]["micro_f1"],
            "map_03": aps[0],
            "map_05": aps[1],
            "map_075": aps[2],
            "avg_map": mean(aps) if all(value is not None for value in aps) else None,
            "boundary_mae_sec": temporal.get("0.5", {}).get("boundary_mae_sec"),
            "negative_query": neg,
            "failures": metrics["failures"],
            "videos": per_video(records, reports, truth, frozen["evaluation"]["aliases"], baseline),
            "systems": {
                **system_metrics(reports),
                "total_submitted_calls": sum(r.usage.model_calls for r in all_reports)
                + sum(failure["model_calls"] for failure in metrics["failures"]),
            },
            "provenance": frozen,
        }
    if not repeats or len(providers) != 1 or len(models) != 1:
        raise ValueError("Provide one experiment with a consistent provider and model")
    primary = [repeats[f"{baseline}/0"] for baseline in BASELINE_NAMES]
    is_mock = providers == {"mock"}
    if not is_mock and len(resolved) > 1:
        raise ValueError(
            "Model version changed across the pilot; comparable aggregate is unavailable"
        )
    b4 = primary[-1]
    warm = repeats.get("B4/1", {}).get("systems", {})
    cold = b4["systems"]
    comparable = (
        cold.get("cache_hits") == 0
        and warm.get("model_calls") == 0
        and warm.get("cache_hits") == cold.get("model_calls")
        and warm.get("avg_latency_sec")
        and all(
            v["status"] == "succeeded" for key in ("B4/0", "B4/1") for v in repeats[key]["videos"]
        )
    )
    experiment_system = read_json(experiment / "systems.json")
    limitations = LIMITATIONS.copy()
    if is_mock:
        limitations.insert(
            0,
            "The mock scripts labels, timestamps and boxes from fixture rules. "
            "All scores and errors below exercise reporting only.",
        )
    return {
        "schema_version": 1,
        "dataset": "Charades-STA pilot",
        "video_count": len(records),
        "model_id": next(iter(models)),
        "is_mock": is_mock,
        "status_label": MOCK_BADGE if is_mock else "LIVE PILOT · PROJECT-DEFINED METRICS",
        "baselines": primary,
        "repeats": repeats,
        "demo": next(v for v in b4["videos"] if v["video_id"] == "C6INR"),
        "systems": {
            **cold,
            "cache_speedup": cold["avg_latency_sec"] / warm["avg_latency_sec"]
            if comparable
            else None,
            "warm_repeat": warm or None,
            "process_peak_rss_bytes": experiment_system["process_peak_rss_bytes"],
            "offline_stream_profile": read_json(profile),
        },
        "provenance": {
            "provider": next(iter(providers)),
            "model_id": next(iter(models)),
            "resolved_models": sorted(resolved),
            "manifest_sha256": manifest_hash,
            "annotations_sha256": annotations_hash,
            "source_csv_sha256": b4["provenance"].get("source_csv_sha256"),
            "queries_sha256": b4["provenance"].get("queries_sha256"),
            "prompt_hashes": b4["provenance"]["prompt_hashes"],
            "config_hash": b4["provenance"]["config_hash"],
            "is_mock": is_mock,
        },
        "related_work": RELATED_WORK,
        "limitations": limitations,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("data/pilot_charades/manifest.jsonl"))
    parser.add_argument(
        "--annotations", type=Path, default=Path("data/pilot_charades/annotations.jsonl")
    )
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/pilot_summary"))
    args = parser.parse_args()
    summary = collect(args.experiment, args.manifest, args.annotations, args.profile)
    summary["failure_cases"] = case_rows(summary)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir) as temporary:
        staging = Path(temporary)
        export_reports(summary, staging)
        metrics = staging / "metrics.json"
        metrics.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        for artifact in staging.iterdir():
            if artifact != metrics:
                artifact.replace(args.output_dir / artifact.name)
        metrics.replace(args.output_dir / metrics.name)


if __name__ == "__main__":
    main()
