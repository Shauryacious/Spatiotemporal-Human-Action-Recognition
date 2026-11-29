"""Freeze the selected media, raw Charades-STA intervals and query plan."""

import argparse
import csv
import hashlib
import json
import os
import subprocess
from collections import defaultdict
from pathlib import Path

from shar.evaluation.dataset import Annotation, DatasetVideo, load_dataset
from shar.schemas import ActionPrediction

# Multi-segment clips with distinct queries and timestamps inside the video stream.
SELECTED = ("C6INR", "VU996", "E002I", "O1LMX", "ZNQVC", "RKJ0C")
NEGATIVE = {
    "video_id": "E002I",
    "query": "Find every occurrence of this action: a person opens a refrigerator.",
    "review": "Offline 1 FPS visual review of the bedroom clip found no refrigerator opening.",
}


def prepare(csv_path, videos, output):
    grouped = defaultdict(list)
    with csv_path.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            grouped[row["video"]].append(row)
    output.mkdir(parents=True, exist_ok=True)
    records, annotations, queries = [], [], {}
    for video_id in SELECTED:
        path = videos / f"{video_id}.mp4"
        duration = float(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=duration",
                    "-of",
                    "csv=p=0",
                    str(path),
                ],
                text=True,
                timeout=20,
            )
        )
        with path.open("rb") as source:
            sha256 = hashlib.file_digest(source, "sha256").hexdigest()
        records.append(
            DatasetVideo(
                video_id=video_id,
                path=os.path.relpath(path, output),
                sha256=sha256,
                duration_sec=duration,
                split="test",
                group_id=video_id,
                source_id=video_id,
                license="User-supplied Charades-STA subset; reuse and provider transfer unverified",
            )
        )
        actions = [
            ActionPrediction(
                id=f"{video_id}-{index}",
                label=row["query"],
                start_sec=float(row["start"]),
                end_sec=float(row["end"]),
                confidence_kind="ground_truth",
            )
            for index, row in enumerate(grouped[video_id], 1)
        ]
        if not actions or any(action.end_sec > duration for action in actions):
            raise ValueError(f"Missing annotations or interval exceeds media for {video_id}")
        annotations.append(Annotation(video_id=video_id, actions=actions))
        sentences = list(dict.fromkeys(action.label for action in actions))
        queries[video_id] = (
            "Find every supported occurrence of these candidate actions. "
            "Use the corresponding sentence verbatim as the label.\n"
            + "\n".join(f"- {sentence}" for sentence in sentences)
        )
        print(f"{path.name}: {duration:.6f} s, {len(actions)} ground-truth interval(s)")
        if video_id == "C6INR":
            for action in actions:
                print(f"  {action.start_sec:g}–{action.end_sec:g} s | {action.label}")
    manifest, truth = output / "manifest.jsonl", output / "annotations.jsonl"
    for path, entries in ((manifest, records), (truth, annotations)):
        path.write_text("".join(entry.model_dump_json() + "\n" for entry in entries))
    load_dataset(manifest, truth)
    (output / "queries.json").write_text(
        json.dumps(
            {
                "positive": queries,
                "negative": NEGATIVE,
                "source_csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path("charades-sta-test-small.csv"))
    parser.add_argument("--videos", type=Path, default=Path("videos_small"))
    parser.add_argument("--output", type=Path, default=Path("data/pilot_charades"))
    args = parser.parse_args()
    prepare(args.csv, args.videos, args.output)
