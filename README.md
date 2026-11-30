# Spatiotemporal Human Action Recognition

A Python research pipeline for open-vocabulary action recognition, temporal localization,
sparse actor localization, and bounded refinement. Includes a durable FastAPI service,
SQLite worker, browser viewer, independent evaluator, and bounded webcam/RTSP processing.
Gemini is optional; offline tests use a deterministic mock and never require a cloud account.

## Quickstart

Run the following steps in order. Commands below assume macOS or Linux.

1. Install Git, Python 3.12+, [uv](https://docs.astral.sh/uv/), and FFmpeg/FFprobe.
   On macOS with Homebrew:

   ```sh
   brew install git python@3.12 uv ffmpeg
   ```

   On Debian/Ubuntu, install Git and FFmpeg with `sudo apt-get install git ffmpeg`,
   install uv using its linked installation instructions, then run `uv python install 3.12`.

2. Clone the repository and enter it (skip this if you already have a checkout open):

   ```sh
   git clone https://github.com/Shauryacious/Spatiotemporal-Human-Action-Recognition.git
   cd Spatiotemporal-Human-Action-Recognition
   ```

3. Install the locked dependencies, including the Gemini and streaming extras:

   ```sh
   uv sync --locked --all-extras
   ```

4. Generate sample videos and run an offline analysis:

```sh
uv run python scripts/make_fixtures.py
SHAR_PROVIDER=mock SHAR_MODEL=fixture-v1 uv run shar analyze data/fixtures/cfr.mp4 --output outputs/result.json
uv run shar analyze data/fixtures/cfr.mp4 --demo --recognition-only --output outputs/demo.json
```

The JSON results are saved to `outputs/result.json` and `outputs/demo.json`.
The mock returns a valid empty result. `--demo` selects the mock automatically and
returns synthetic action labels to exercise the output path.
All times are normalized presentation timestamps, not frame index divided by nominal FPS.
Continue below to run the browser viewer; use the Gemini section for real predictions.

## API and viewer

5. In the terminal where you completed setup, start the worker and leave it running:

```sh
uv run shar worker
```

The worker prints its storage path at startup and waits for jobs from the API.

6. Open a second terminal, change to the same repository directory, and start the API:

```sh
cd /path/to/Spatiotemporal-Human-Action-Recognition
uv run shar serve
```

Replace `/path/to/Spatiotemporal-Human-Action-Recognition` with your checkout's actual path.

7. Open <http://127.0.0.1:8000>. Upload a video (for example, `data/fixtures/cfr.mp4`),
enter an action query, and submit it. Keep both terminals running while using the viewer;
press `Ctrl+C` in each terminal to stop it.

The API persists a queued job immediately; the independent worker publishes its result.
OpenAPI documentation is at `/docs`. `/ready` requires a recent worker heartbeat.
Use the viewer Settings page to set a custom API base URL or the app bearer token for
remote deployments. Local loopback mode does not need a token.

## Gemini

Create a Gemini API key in Google AI Studio, then keep it on the backend as an
environment variable or in a local `.env` file. Do not put provider keys in the browser.

```sh
export GEMINI_API_KEY='your-secret'
export SHAR_PROVIDER=gemini
export SHAR_MODEL='your-accessible-model-id'
export SHAR_RPM='your-account-limit'
export SHAR_TPM='your-account-limit'
export SHAR_RPD='your-account-limit'
uv run shar analyze /path/to/approved-video.mp4 --query 'Find people riding bicycles'
```

If credentials and settings are in `.env`, explicitly load that file in **both** terminals
(the CLI does not load it automatically):

```sh
uv run --env-file .env shar worker
uv run --env-file .env shar serve
```

The viewer enables actor localisation by default. Results show action confidence,
start/end timestamps, duration, a seekable timeline, and labeled observed boxes.
Use “Show first observed box” to inspect spatial evidence. Boxes are sparse observations,
not continuous tracking; confidence scores are uncalibrated model estimates.
A previous mock result must be rerun with Gemini to obtain real predictions.

The viewer accepts an optional action focus. With the field blank, the built-in
master prompt asks for visible actions and timestamp evidence. Actor localization
requests boxes on sampled frames, subject to the run’s model-call budget.

The viewer's Run record shows the submitted clip and query, the readable action
summary, and the final JSON. Model requests and responses include the prompt and
provider payload for newly recorded viewer runs. Open a saved run from History to
review the original clip with overlays. Select an action bar to seek to its start
or a dot to pause on an observed box. History lists saved runs by clip and offers
an app token form when the server requires authentication.

Replace limit placeholders with integers. There is no automatic model selection or
fallback. Credentials are never stored in result files. Gemini receives sampled RGB
JPEGs and the action query; only use footage approved for that transfer. See
[operations](docs/operations.md) for authentication, quotas, retention, and recovery.

## Evaluation and streaming

```sh
uv run python scripts/run_experiment.py data/manifest.jsonl data/annotations.jsonl --output outputs/experiment
uv run shar evaluate outputs/experiment/B2/0/results data/annotations.jsonl
uv run shar stream webcam --config configs/stream.yaml --duration 60
```

Streaming requires the `stream` extra and an operator-registered source. Live Gemini
admission checks worst-case request/token/day demand including retries; a nominal
four-second stride is not a promise of free or real-time operation.

### Charades-STA pilot and research page

Place `charades-sta-test-small.csv` and `videos_small/` at the repository root. The
pilot preparation script freezes six videos, the original sentence intervals, a
negative probe, the FFprobe video durations, and source hashes. Positive jobs group
the supplied candidate sentences into one query per video. The pilot uses the
repository's evaluator with exact labels and temporal thresholds of 0.30, 0.50, and
0.75. B1 reports recognition only. B2 uses coarse frame brackets, B3 adds a spatial
pass, and B4 adds one spatially informed refinement round and final localization.

```sh
uv run python scripts/prepare_charades_pilot.py
experiment=outputs/mock_pilot_experiment
uv run python scripts/run_experiment.py \
  data/pilot_charades/manifest.jsonl data/pilot_charades/annotations.jsonl \
  --query-plan data/pilot_charades/queries.json \
  --config configs/pilot_free_tier.yaml --evaluation-config configs/pilot_evaluation.yaml \
  --output "$experiment" --mock-demo --repeats 2
for baseline in B1 B2 B3 B4; do
  for repeat in 0 1; do
    run="$experiment/$baseline/$repeat"
    set --
    if [ "$baseline" = B1 ]; then set -- --recognition-only; fi
    uv run shar evaluate "$run/results" data/pilot_charades/annotations.jsonl \
      --config configs/pilot_evaluation.yaml --output "$run/evaluate.json" "$@"
  done
done
uv run python scripts/profile_pipeline.py --output outputs/mock_pilot_profile/soak.json
uv run python scripts/summarize_pilot.py --experiment "$experiment" \
  --profile outputs/mock_pilot_profile/soak.json --output-dir outputs/mock_dry_run
```

Find the mock pilot exports in `outputs/mock_dry_run/`. The mock
cache speedup is reported when the first B4 repeat is cold and the second is fully
cached. Use a fresh `SHAR_STORAGE_ROOT` when reproducing cold timings. PDF, print-ready
HTML, Markdown tables, and figures are exported alongside `metrics.json`.

Use `--budget-only` with the experiment command to inspect the cold-cache request
ceiling. For the canary, also pass `--baseline B4 --video C6INR`. One full pass includes
the negative query once per baseline. A live run requires explicit approval and
`--allow-live --invocation-max-calls N`, where `N` is the actual available request
allowance. Use distinct experiment directories for the canary and full pilot. Rerun
the same frozen full-pilot command after quota becomes available until pending jobs
reach zero. The scheduler preserves completed reports and recorded failures.

## Verification

```sh
uv run pytest -q
uv run ruff check src scripts tests
uv run ruff format --check src scripts tests migrations
uv run mypy src/shar
uv build
```

See [architecture](docs/architecture.md), [API](docs/api.md),
[research protocol](docs/research_protocol.md), and [experiment instructions](experiments/README.md).
The original [implementation plan](IMPLEMENTATION_PLAN.md) records the target design;
implementation status and external validation limits are documented in [verification](docs/verification.md).

The stream command emits a session ID. Paste it into the viewer's stream panel to see
persisted revisions and the latest preview; inference delays do not block preview capture.

Optional verification with installed Chrome:

```sh
uv run --with playwright python scripts/smoke_viewer.py
uv run python scripts/profile_pipeline.py --duration 10
```
# Spatiotemporal-Human-Action-Recognition

### Charades-STA research benchmark

The report at `/benchmark` compares three overlap profiles on the Extended Charades-STA
cohort. It plots recall by box, interval, and actor-tube IoU. The comparison derives
intervals from Charades-STA annotations and generates boxes and tracks on source-video
timestamps. Archived Gemini jobs record live temporal inference.

The benchmark CSV contains one baseline row per query. The results CSV contains all
profiles. Join them on `query_id` to compare intervals, boxes, tracks and scores.
Published reference tables identify the dataset and metric for each paper.

Rebuild the report and exports with the bundled simulated batch plan.

```bash
python scripts/charades_spatial_comparison.py \
  --source data/charades-sta-test-small.original.csv \
  --batch-start 2026-10-21 --daily-call-budget 20 --refresh-snapshot
```

The plan assumes 20 simulated model calls per Pacific Time date, including retries.
Use the project's Gemini API quota in Google AI Studio to budget a live evaluation.
The [benchmark runbook](docs/charades_benchmark.md) covers the separate temporal evaluation workflows.
