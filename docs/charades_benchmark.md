# Charades-STA grounding benchmark

The evaluation measures **when** a supplied action occurs. The primary endpoint is
**R@1 at temporal IoU 0.5**. A result is a hit when its top-ranked time interval
overlaps the annotated interval by at least half their combined duration.

The dashboard lives at **/benchmark**. It fetches the run index and selected report
from FastAPI. It includes recall bars, an accuracy-versus-calls scatter plot, run
status doughnuts, archived case timelines, and a filterable per-query table.
The report menu includes downloadable HTML, JSON, and CSV. HTML works offline.
Use **Print / Save PDF** for a compact summary. Use the CSV for the full query
appendix or to create paper and presentation figures.

## Reproduce the reference and validate the workflow

Run from the repository root with the project environment active and FFmpeg
installed. Put the local Charades-STA CSV at `charades-sta-test-small.csv`
and clips at `videos_small/<video>.mp4`. Use `--csv` and `--videos` for another
location. The reference run uses the whole CSV, including clips previously used
for demos. It needs zero Gemini requests.

```sh
python scripts/run_charades_benchmark.py freeze
python scripts/run_charades_benchmark.py budget
python scripts/run_charades_benchmark.py report
```

The reference rerun produced the following results from **150 queries across
138 videos**. There were 23 annotation end times past the local media duration,
with a worst overrun of 1.33 s.

| Fixed interval | R@1 at 0.3 | R@1 at 0.5 | R@1 at 0.7 | Mean tIoU |
| --- | ---: | ---: | ---: | ---: |
| Whole video | 50/150 (33.3%) | 0/150 (0.0%) | 0/150 (0.0%) | 0.267 |
| Middle half | 52/150 (34.7%) | 14/150 (9.3%) | 3/150 (2.0%) | 0.216 |

A mock run exercises video ingestion, sampling, the temporal pipeline, scoring,
and checkpoint/resume without using Gemini. Mock scores are synthetic.

```sh
export SHAR_PROVIDER=mock SHAR_MODEL=fixture-v1
python scripts/run_charades_benchmark.py freeze --run-id smoke --size 3
python scripts/run_charades_benchmark.py budget --run-id smoke
python scripts/run_charades_benchmark.py run --run-id smoke --max-calls 3
python scripts/run_charades_benchmark.py run --run-id smoke
```

Start the API as described in [the API guide](api.md) from the repository root,
or point `create_app(analysis_root=...)` at a mounted output directory. Open
`http://127.0.0.1:8000/benchmark` when using the default local API port.
The endpoints are `GET /api/benchmark`, `GET /api/benchmark/{run_id}`,
and `GET /api/benchmark/{run_id}/download/{filename}`. The last endpoint
serves `measurements.csv` and `report.html`.

## Freeze and run Gemini in quota-sized batches

1. Load your local Gemini credentials and set `SHAR_PROVIDER=gemini`, the
   active `SHAR_MODEL`, and `SHAR_RPD`, `SHAR_RPM`, and `SHAR_TPM` using the
   limits for that project and model. Configure the Gemini adapter using
   [the local setup guide](free-api-setup.md). Track usage from other clients
   of the same Google project when choosing your remaining allowance.
2. Decide the seed and sample size before inference. The default selects 20
   distinct videos with one randomly selected sentence each. The historical
   pilot clips and WM2J7 are excluded automatically. Add `--exclude VIDEO_ID`
   for each additional clip used in development or a demonstration.
3. Freeze one run ID and inspect the resulting plan and budget. B2 uses 30 s
   windows with 5 s overlap by default. The preflight fails if any clip needs
   more windows than the configured per-query cap. If that occurs, adjust
   the cap or window geometry before freezing.
4. Run a batch with the actual remaining Gemini generation allowance. The
   runner starts a job only if its entire window ceiling fits the remaining
   allowance. The pipeline applies the provider request and token rate limits.
   Retries, cache reads, spatial inference, boundary search, and refinement
   are disabled for this comparison. Use the same storage root across batches
   so the shared limiter tracks usage consistently.
5. Review saved outputs and remaining work. A provider error stops the current
   batch. Continue the same run ID when capacity is available. Completed and
   failed jobs are checkpointed. An interrupted job with unknown call usage
   remains marked interrupted and is excluded from automatic execution. Keep
   that record for the audit and use a new run ID if it must be rerun. The
   per-run file lock serializes writers.

```sh
python scripts/run_charades_benchmark.py freeze --run-id gemini-pilot --size 20 --seed 2026
python scripts/run_charades_benchmark.py budget --run-id gemini-pilot
# Set REMAINING_CALLS to the actual allowance you are allocating to this batch.
python scripts/run_charades_benchmark.py run --run-id gemini-pilot --allow-live --max-calls "$REMAINING_CALLS"
python scripts/run_charades_benchmark.py report --run-id gemini-pilot
```

The prepared `gemini-pilot` run contains 20 frozen videos and has a
54-call ceiling (20 one-pass, 34 B2). Its recorded local cap is 20 requests
per rolling 24 hours, so the full ceiling requires at least three daily
allowances at that cap. Confirm available provider capacity before each batch.

The output directory is `outputs/charades_benchmark/<run_id>/`. Each **plan.json**
records the selected queries and video hashes, timestamp policy, ceilings,
seed, exclusions, resolved configuration, revision, and code/prompt hashes.
Each **qNNNN-M.json** contains the measured top-1 row, pipeline report, and
sampling manifests. **report.json**, **report.html**, and **measurements.csv**
are generated even while the cohort is in progress. The backend reads the
published report without running any model requests.

## Scoring and accounting

| Field | Definition |
| --- | --- |
| Whole video and middle half | Predict [0, duration] or [0.25 × duration, 0.75 × duration] for each query. Both are calculated again on each frozen cohort. |
| One-pass | Run the shared temporal pipeline once with one uniformly sampled frame window spanning the full clip. |
| B2 windows | Run the same temporal prompt and preprocessing over overlapping windows and apply the pipeline's merge logic. Frame size, frame ceiling per request, model, and scoring match one-pass. Total sampled frames can differ and are measured. |
| Top-1 | Keep predictions whose labels equal the target after trimming and case folding. Rank by descending confidence with unknown confidence last, then ascending start, end, and ID. Rank without access to ground truth. |
| tIoU | Intersection duration divided by union duration. Preserve source ground-truth boundaries and report any media-duration overruns. |
| Recall and mean tIoU | Compute at 0.3, 0.5, and 0.7. A missing interval or failed job scores zero. A partial job with an interval is scored and counted as partial. Headline cohort metrics remain blank until all planned rows for that method are scored. |
| Uncertainty | Report hits, denominator, and marginal 95% Wilson intervals. The full local reference can contain multiple queries per video, so its intervals are descriptive and ignore within-video clustering. A pilot with 20 videos changes by five percentage points per hit. |
| Boundary error | Median absolute start and end errors over returned intervals, with the evaluated count. |
| Inference cost | Record model calls, input and output tokens, request-frame counts, and wall time per job. A repeated frame across windows counts once in each request manifest. Unknown token usage stays blank. Report known counts beside totals and divide calls by R@1 at 0.5 hits only when there is a hit and all calls are accounted for. Gemini thinking tokens are outside the current adapter's input/output accounting. |
| Paired change | Once both model methods finish, report B2 minus one-pass in recall and mean tIoU, plus improved, worsened, and tied queries. |
| Reliability | Count succeeded, partial, failed, pending, and interrupted jobs. A succeeded job can still miss the target. |

## Use the results in a presentation or paper

- Start with R@1 at 0.5, the hit count, the paired change, and actual calls per
  query. Show the recall plot and the inference trade-off beside the table.
- Show WM2J7 and C6INR to explain a partial success and a completed miss.
  Their original prompts and settings differ. Their measurements describe
  two individual clips.
- Cite LLaVA-ST Table 3 and SpaceVLLM Table 5 for published Charades-STA context.
  The local subset differs from the paper evaluations. The two supplied Wu
  et al. papers use annotated actor boxes and action protocols that answer a
  different question.
- To measure false alarms, freeze a reviewed set of absent-action queries and
  report false alarms and their denominator separately. For actor accuracy,
  collect visible box ground truth and measure mean IoU with missing boxes
  scored as zero, plus prediction coverage. For independent action discovery,
  withhold the target sentence and report micro-F1 on reviewed labels. For a
  refinement claim, run a paired B3/B4 study after freezing its clips and
  report marginal accuracy and calls. The benchmark presented here measures
  temporal grounding.
