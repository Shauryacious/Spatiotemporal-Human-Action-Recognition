# Spatiotemporal Human Action Recognition — System Design

> Presentation guide: high-level design (HLD), subsystem low-level design (LLD), and speaker notes. Diagrams describe the current implementation; optional features are identified explicitly. Example predictions are illustrative, not measured results.

## 1. Project overview

The system accepts a recorded video or an operator-registered live stream together with a natural-language action query. It identifies observable actions, estimates when they occur, and optionally locates the actors in sampled frames. Results appear as structured reports, a seekable timeline, and sparse bounding-box observations.

**Example question:** “Find people riding bicycles.”

| Question answered | Capability | Output |
|---|---|---|
| What happens? | Open-vocabulary recognition | Action labels and frame evidence |
| When does it happen? | Temporal localization | Start/end times and boundary uncertainty |
| Where is the actor? | Optional spatial localization | Observed boxes associated into sparse tracks |
| How trustworthy is the processing record? | Validation and provenance | Coverage, warnings, revisions, model/configuration information |

“Open vocabulary” means the query can describe actions in natural language without selecting from a fixed application label list. Recognition quality still depends on the selected model and supplied visual evidence.

**Say in class:** “Our system connects a human action query to visual evidence and returns what happened, when it happened, and where the actor was observed.”

## 2. HLD — whole-system architecture

```mermaid
flowchart TB
    subgraph Inputs["Input layer"]
        Video["Recorded video"]
        Live["Registered webcam or RTSP source"]
        Query["Natural-language action query"]
    end
    subgraph Entry["Ingestion and control"]
        API["Browser / FastAPI / CLI"]
        Ingest["Validate and store video"]
        Jobs["SQLite durable job queue"]
        Worker["Independent leased worker"]
        Capture["Capture thread and bounded frame ring"]
        Schedule["Latest-window stream scheduler"]
    end
    subgraph Analysis["Processing and AI analysis"]
        Prep["Decode, window, sample and prepare frames"]
        Model["Multimodal requests: frames + query + schema"]
        Parse["Parse and validate structured evidence"]
        FilePost["File: merge proposals, refine boundaries,<br/>then optionally localize actors"]
        LivePost["Live: optionally localize and refine,<br/>then update event revisions"]
    end
    subgraph Results["Persistence and presentation"]
        Report["Versioned report / stream event records"]
        Storage["SQLite records and local artifacts"]
        Viewer["Browser video, timeline and observed boxes"]
        Eval["Independent ground-truth evaluation"]
    end
    Video --> API --> Ingest --> Jobs --> Worker --> Prep
    Live --> Capture --> Schedule --> Model
    Query --> API
    Query --> Schedule
    Prep --> Model --> Parse
    Parse --> FilePost --> Report
    Parse --> LivePost --> Report
    Report --> Storage --> Viewer
    Report --> Eval
```

### Architecture explanation

1. **Ingestion layer:** accepts media and an action query through controlled entry points.
2. **Processing services:** persist file-analysis jobs and run them outside HTTP request handling; live capture runs independently of inference.
3. **Pre-processing engine:** produces compact, timestamped visual evidence.
4. **AI multimodal analysis:** sends visual evidence and task instructions to a provider through a common interface.
5. **Inference and parsing:** validates model output before using its predictions or frame references.
6. **Post-processing:** consolidates temporal proposals, refines boundaries, and optionally associates actor observations.
7. **Result layer:** persists evidence and exposes it to visualization and evaluation.

These are logical modules within a Python application, with separate API and worker processes. They are not independently deployed microservices. SQLite and local artifact storage support the current deployment.

**Say in class:** “We separate input handling, expensive analysis, and result presentation so a slow model call does not hold open the upload request.”

## 3. LLD — ingestion layer: video, live stream, and action query

### Responsibility

Convert user intent and media into an owned video asset or a controlled live session. A query is task context: it is paired with media rather than processed as an independent video source.

```mermaid
flowchart TB
    File["Video upload or CLI file"] --> Copy["Copy in bounded chunks<br/>to managed storage"]
    Copy --> Hash["Compute SHA-256 and enforce size limit"]
    Hash --> Probe["Inspect media in isolated process"]
    Probe --> Valid{"Valid and within configured limits?"}
    Valid -->|Yes| Asset["VideoAsset: ID, owner, hash,<br/>metadata, managed path"]
    Valid -->|No| Reject["Remove incomplete artifacts<br/>and return structured error"]
    Text["Action query + task options"] --> Request["Validate submission and owner access"]
    Asset --> Request
    Request --> Job["Persist analysis job"]
    Camera["Operator-selected source name"] --> Registry{"Registered source and<br/>quota admission passed?"}
    Registry -->|Yes| Session["Start capture and live session"]
    Registry -->|No| Deny["Reject stream startup"]
    LiveQuery["CLI stream query or default description query"] --> Session
```

### Technical gist

- **Recorded video:** uploads and CLI files pass through managed ingestion; the input file is copied into application-controlled storage.
- **Media inspection:** establishes duration, dimensions, rotation, codec, time base, and frame metadata used later in analysis.
- **Action query:** travels with task options such as temporal localization, spatial localization, and refinement.
- **Live stream:** an operator starts the session through the CLI using a configured source registry. The browser can inspect an existing session.
- **Ownership:** API access to videos, jobs, and stream sessions is scoped to an owner.
- **Input boundary:** arbitrary remote video URL fetching is disabled.

**Output:** a `VideoAsset` plus validated job request, or a running stream session with query context.

**Code map:** `video/ingest.py`, `video/reader.py`, `api/routes.py`, `api/auth.py`, `cli.py`.

**Say in class:** “The ingestion layer establishes both the media identity and the user's analysis intent before any model request is made.”

## 4. LLD — processing services and job orchestration

### Responsibility

Run recorded-video analysis asynchronously, retain progress, and control which worker may publish results.

```mermaid
sequenceDiagram
    actor User
    participant UI as Browser
    participant API as FastAPI
    participant DB as SQLite
    participant W as Worker
    participant P as Analysis pipeline
    participant FS as Artifact storage
    User->>UI: Upload video and enter query
    UI->>API: POST /videos
    API->>FS: Store and inspect media
    API->>DB: Save video metadata
    API-->>UI: Video ID
    UI->>API: POST /jobs or /localize
    API->>DB: Persist owned job and idempotency record
    API-->>UI: 202 Accepted and job ID
    W->>DB: Claim queued job with lease token
    W->>P: Run media analysis
    loop While processing
        P-->>W: Stage and checkpoint updates
        W->>DB: Progress and lease heartbeat
        UI->>API: Poll job status
        API-->>UI: Current stage and activity
    end
    P-->>W: Validated report
    W->>FS: Atomically write result artifact
    W->>DB: Publish report pointer and relational results
    UI->>API: GET /results/{job_id}
    API-->>UI: Completed report
```

### Technical gist

- The API records work immediately; a separate worker executes it.
- Owner-scoped **idempotency keys** prevent duplicate submissions for the same request.
- A **lease token** gives a worker temporary authority over a job; stale workers cannot publish after losing ownership.
- Progress events make stages such as sampling, analysis, refinement, and localization visible.
- Deadlines, cancellation, model-call limits, and optional spend limits bound execution.
- Job states include `queued`, `running`, `retry_wait`, `succeeded`, `partial`, `failed`, and `cancelled`.
- Execution is **at least once**: a crash can cause repeated work or provider calls. Cached responses and saved run responses reduce repetition.

**Output:** a completed or partial report, or an explicit failure/cancellation record.

**Code map:** `workers/queue.py`, `workers/runner.py`, `storage/repository.py`.

**Say in class:** “The queue makes processing durable, while worker leases protect the system from two workers publishing conflicting results.”

## 5. LLD — pre-processing engine and video preparation

### Responsibility

Transform a long video into bounded batches of readable frames with accurate temporal identities.

```mermaid
flowchart TB
    Source["Managed video and metadata"] --> Decode["Decode in presentation order<br/>and account for display rotation"]
    Decode --> Time["Normalize presentation timestamps"]
    Time --> Windows["Create overlapping analysis windows"]
    Windows --> Sample["Select coarse timestamp targets<br/>and nearest available frames"]
    Sample --> Motion{"Motion sampling enabled?"}
    Motion -->|Yes| Extra["Add bounded high-change frames"]
    Motion -->|No| Prepare["Convert to RGB and resize<br/>while preserving aspect ratio"]
    Extra --> Prepare
    Prepare --> JPEG["Encode JPEG and hash prepared image"]
    JPEG --> Manifest["FrameRecord: ID, index, PTS, time,<br/>image hash and transform"]
    Manifest --> Request["Frame and byte limits checked<br/>before model request"]
    Fine["Later refinement / spatial request"] --> Dense["Sample more densely near boundaries<br/>or across final action interval"]
    Dense --> Prepare
```

### Technical gist

- **Windowing:** overlapping windows keep model inputs manageable and supply evidence around window edges.
- **Coarse sampling:** a sparse first pass covers the full video at lower inference cost.
- **Fine sampling:** later passes inspect boundary neighborhoods or actor locations more closely.
- **Time correctness:** timestamps derive from presentation timestamps (PTS), rather than frame number divided by nominal FPS. This matters for variable-frame-rate video.
- **Image preparation:** RGB conversion, aspect-preserving resize, and JPEG compression reduce payload size.
- **Evidence manifest:** each frame retains an ID, presentation index, timestamp, hash, and coordinate transform.
- **Bounded input:** frame count and total JPEG bytes must fit configured request limits; an oversized request is rejected.

The default YAML profile uses **30-second windows**, **5-second overlap**, **1 FPS coarse sampling**, and **4 FPS fine sampling**. Actual selected-frame density is also limited by configured caps; profiles and server settings can change these values.

**Output:** ordered `FrameRecord` objects ready for model requests.

**Code map:** `video/reader.py`, `video/sampling.py`, `video/preprocess.py`.

**Say in class:** “We first look broadly at a video, then spend additional visual detail where timing or actor location needs closer inspection.”

## 6. LLD — AI multimodal analysis

### Responsibility

Combine the query, task instructions, and visual evidence into a structured model request.

```mermaid
flowchart TB
    Query["Action query"] --> Build["Build task-specific prompt"]
    Frames["Timestamped frames and evidence manifest"] --> Build
    Task["Task: recognize / temporal / refine / spatial"] --> Build
    Schema["Expected response schema"] --> Build
    Build --> Key["Compute request cache key"]
    Key --> Hit{"Saved or cached response available?"}
    Hit -->|Yes| Validate["Local response validation"]
    Hit -->|No| Limits["Check deadline, call budget,<br/>quota and optional spend budget"]
    Limits --> Adapter["MultimodalModel interface"]
    Adapter --> Gemini["Gemini adapter for real inference"]
    Adapter --> Mock["Deterministic mock for offline testing"]
    Gemini --> Response["Structured model response and usage"]
    Mock --> Response
    Response --> Validate
    Validate --> Good{"Valid response?"}
    Good -->|Yes| Cache["Save validated response for reuse"]
    Cache --> Payload["Typed ModelPayload"]
    Good -->|No| Failure["Record validation failure<br/>and apply configured retry policy"]
```

### Technical gist

- **Recognition task:** returns action labels with frame evidence.
- **Temporal task:** returns action intervals and supporting frame references.
- **Refinement task:** revisits a candidate using additional evidence and per-frame presence states.
- **Spatial task:** returns actor-box observations within an action interval.
- A shared provider interface isolates the pipeline from provider SDK details.
- The primary image path sends sampled RGB JPEGs and text. Gemini also has an optional native-video strategy that prepares a silent clip and maps clip-relative times back to video time.
- Cache identity includes owner, media/frame evidence, query, prompt version, model, schema, and resolved configuration.
- Gemini performs real predictions. The default mock produces valid empty output; demo mode supplies synthetic labels for demonstration.

This project orchestrates inference from an existing multimodal model. It does not implement a model-training pipeline or a separate speech/audio-understanding stage.

**Output:** a locally validated `ModelPayload` containing predictions, recognition labels, tracks, and/or presence evidence.

**Code map:** `inference/prompts.py`, `inference/multimodal/base.py`, `gemini.py`, `mock.py`, `cache.py`, and `prompts/`.

**Say in class:** “The model interprets the images in the context of the question, but its answer must satisfy our local evidence contract before entering the result pipeline.”

## 7. LLD — inference parsing and evidence validation

### Responsibility

Turn provider responses into typed, internally consistent predictions and reject unsupported references.

```mermaid
flowchart TB
    Raw["Provider response"] --> Finish{"Completed with accepted finish reason?"}
    Finish -->|No| Refusal["Refusal or incomplete-response error"]
    Finish -->|Yes| Parse["Parse JSON with strict Pydantic schema"]
    Parse --> Structure["Check types, finite numbers,<br/>unique IDs and normalized boxes"]
    Structure --> Bounds["Check intervals lie inside request bounds"]
    Bounds --> Evidence["Check evidence IDs exist<br/>and support the proposed interval"]
    Evidence --> Spatial["Match spatial frame ID, timestamp,<br/>presentation index and observed flag"]
    Spatial --> Actors["Check actor references and task constraints"]
    Actors --> Accepted["Accept typed payload"]
    Parse -.->|Invalid| Error["INVALID_MODEL_OUTPUT"]
    Structure -.->|Invalid| Error
    Bounds -.->|Invalid| Error
    Evidence -.->|Invalid| Error
    Spatial -.->|Invalid| Error
    Actors -.->|Invalid| Error
    Error --> Policy["Stop or retry within configured policy<br/>and remaining budget"]
```

### Technical gist

- Prediction start must precede end, and both must stay inside the request's time range.
- Evidence IDs must refer to supplied frames, including evidence inside the predicted interval.
- Bounding boxes use normalized coordinates and must stay inside the displayed image.
- Spatial observations must match the supplied frame's exact timestamp and presentation index.
- Recognition-only responses cannot fabricate temporal predictions.
- Unknown confidence remains `null`; model confidence is an uncalibrated estimate.
- Validation establishes structural consistency and evidence linkage. It does not prove that the model interpreted an action correctly.

A failed analysis window is recorded separately from a successfully analyzed window containing no detected action. This prevents missing coverage from appearing as a negative prediction.

**Output:** validated evidence or a structured error with an explicit processing consequence.

**Code map:** `inference/validation.py`, `schemas.py`, `errors.py`.

**Say in class:** “Valid JSON alone is insufficient: timestamps, frame references, and actor references must agree with the evidence we actually supplied.”

## 8. LLD — temporal localization and proposal consolidation

### Responsibility

Consolidate window-level predictions into a coherent set of action intervals.

```mermaid
flowchart TB
    Windows["Validated predictions from overlapping windows"] --> IDs["Namespace prediction and actor IDs per window"]
    IDs --> Boundaries["Attach initial boundary uncertainty<br/>using available sample times"]
    Boundaries --> Filter["Filter by proposal threshold<br/>and candidate cap"]
    Filter --> Stitch{"Stitching enabled and<br/>continuity evidence agrees?"}
    Stitch -->|Yes| Join["Join compatible overlapping proposals"]
    Stitch -->|No| Keep["Keep separate proposals"]
    Join --> NMS["Temporal non-maximum suppression"]
    Keep --> NMS
    NMS --> Candidates["Bounded set of action candidates"]
    Candidates --> Refine["Optional boundary search and refinement"]
```

### Technical gist

- **Proposal filtering:** removes low-confidence proposals when confidence is known; unknown scores are preserved rather than treated as zero.
- **Stitching:** requires matching labels, actor/evidence compatibility, overlapping evidence, and agreeing continuation flags.
- **Temporal NMS:** suppresses duplicates using temporal intersection-over-union (tIoU), label agreement, and actor/evidence compatibility.
- **Identity caution:** two unknown actors are not automatically the same person.
- **Boundary uncertainty:** records a range supported by sample times, including whether a boundary is truncated by the analysis window.

`tIoU = duration of interval intersection / duration of interval union`

**Illustrative example:** proposals at 10–18 s and 16–24 s may represent one continuing action. They are joined only when the evidence and continuation conditions support that interpretation.

**Output:** consolidated action candidates ready for closer boundary analysis.

**Code map:** `inference/temporal/proposals.py`, `merge.py`, `pipeline.py`.

**Say in class:** “Overlap provides useful context but can also produce duplicates. Consolidation removes duplication without assuming every similar action belongs to the same actor.”

## 9. LLD — boundary search and bounded refinement

### Responsibility

Improve temporal boundaries using additional visual evidence while retaining the last supported interval.

```mermaid
flowchart TB
    Candidate["Current action interval"] --> Budget{"Rounds, calls and time available?"}
    Budget -->|No| Return["Return last valid interval<br/>and recorded stop reason"]
    Budget -->|Yes| Dense["Sample additional boundary evidence"]
    Dense --> New{"New evidence available?"}
    New -->|No| Return
    New -->|Yes| Infer["Request refined interval<br/>and per-frame presence states"]
    Infer --> Validate["Validate response and require<br/>local absent/present support for moves"]
    Validate --> Supported{"Boundary update supported?"}
    Supported -->|No| Reject["Reject update and retain previous interval"]
    Reject --> Return
    Supported -->|Yes| Accept["Accept update and record revision"]
    Accept --> Stop{"Converged, repeated state,<br/>or oscillation detected?"}
    Stop -->|Yes| Return
    Stop -->|No| Budget
```

### Technical gist

- The file pipeline can run optional boundary search followed by refinement, subject to a bounded call allocation.
- Fine sampling concentrates on neighborhoods around the current start and end.
- The model supplies frame-level `present`, `absent`, or `uncertain` states.
- A moved boundary must be supported by local absent/present transitions; an unsupported suggestion is rejected.
- Stop conditions include convergence, no new evidence, repeated states, oscillation, maximum rounds, and budget/error limits.
- Every accepted or rejected revision is recorded for explanation and debugging.
- Live refinement can reuse frames still available in the bounded ring; it does not have unlimited historical video available.

**Output:** a refined interval, its revision history, and an explicit stop reason.

**Code map:** `inference/refinement.py`, `inference/temporal/boundaries.py`.

**Say in class:** “Refinement is a controlled second look. A proposed boundary change is accepted only when the supplied frames support it.”

## 10. LLD — spatial localization and sparse actor association

### Responsibility

Locate actors in observed frames and associate compatible observations over short time gaps.

```mermaid
flowchart TB
    Interval["Final file-action interval<br/>or current live-action candidate"] --> Frames["Select frames inside the action interval"]
    Frames --> Spatial["Spatial model request with action context"]
    Spatial --> Validate["Validate observed box and frame references"]
    Validate --> Observations["Collect timestamped detections"]
    Observations --> Gate["Gate matches by time gap,<br/>box IoU or center distance"]
    Gate --> Cost["Build candidate association costs"]
    Cost --> Match["Hungarian assignment"]
    Match --> Clear{"Match is admissible<br/>and sufficiently unambiguous?"}
    Clear -->|Yes| Extend["Append observation to existing track"]
    Clear -->|No| New["Create provisional or ambiguous track"]
    Extend --> Tracks["Sparse ActorTrack records"]
    New --> Tracks
    Tracks --> Link["Link action to actor IDs<br/>and set localization status"]
```

### Technical gist

- Recorded videos sample the final action interval at the fine rate, subject to frame limits.
- The multimodal localizer proposes normalized boxes tied to observed frames.
- Local association uses temporal proximity, bounding-box IoU, and center distance.
- Hungarian assignment selects matches across candidate tracks and detections; ambiguous matches remain explicitly marked.
- Outputs are **sparse observations**, not continuously estimated boxes for every video frame.
- Track IDs represent local association hypotheses, not verified real-world identities or reliable re-identification across cameras.
- Spatial analysis is optional. The default YAML disables it, while the browser viewer enables actor localization by default.

**Output:** actor tracks, observed boxes, action-to-actor links, and spatial status.

**Code map:** `inference/spatial/localizer.py`, `association.py`.

**Say in class:** “Spatial localization adds where the actor was observed, while association connects compatible observations without claiming continuous tracking.”

## 11. LLD — live-stream processing

### Responsibility

Keep capture and preview responsive while bounded asynchronous inference processes recent windows.

```mermaid
flowchart TB
    Source["Registered webcam / RTSP source"] --> Capture["Dedicated blocking capture thread"]
    Capture --> Prepare["Prepare frame with sequence,<br/>session time and reconnect epoch"]
    Prepare --> Ring["Locked bounded frame ring"]
    Ring --> Preview["Latest compressed preview"]
    Ring --> Schedule["Async scheduler selects current-epoch<br/>windows at configured stride"]
    Schedule --> Pending["Single pending-window queue"]
    Pending --> Replace["If full, replace stale pending work<br/>and record dropped interval"]
    Pending --> Analyze["Temporal inference and validation"]
    Analyze --> Spatial["Optional actor localization"]
    Spatial --> Refine["Optional refinement using ring evidence"]
    Refine --> Events["Event tracker: provisional,<br/>updated and finalized revisions"]
    Events --> Persist["Persist events, tracks and window diagnostics"]
    Persist --> Viewer["Viewer polls session events"]
    Preview --> Viewer
    Capture -.->|Reconnect| Epoch["Increment epoch to break continuity"]
    Epoch -.-> Schedule
```

### Technical gist

- Capture has its own thread; slow model requests do not directly block image acquisition.
- A bounded ring limits memory use by retaining recent frames.
- The pending queue holds one waiting window. Newer work replaces stale pending work under overload.
- Dropped windows and failed windows create explicit coverage gaps.
- Reconnect epochs prevent event continuity from crossing a broken camera connection.
- Event revisions distinguish provisional observations from updated and finalized events.
- Stream startup checks configured worst-case quota demand, including retry assumptions.
- Processing latency depends on model response time and quotas; a window stride is not a guarantee of real-time inference.

**Difference from file analysis:** the live path prioritizes recent evidence and event revisions; the file path processes a finite video's windows and assembles one report. Their post-processing order differs, as shown in the HLD.

**Output:** preview images, event revisions, sparse tracks, dropped-window diagnostics, and a session summary.

**Code map:** `video/stream.py`, stream CLI handling, and stream API routes.

**Say in class:** “When inference falls behind, the system keeps recent work instead of accumulating an unlimited backlog, and it reports the resulting gaps.”

## 12. LLD — result assembly and storage

### Responsibility

Create a reproducible report and publish file-analysis results consistently.

```mermaid
flowchart TB
    Actions["Final predictions and recognition labels"] --> Assemble["Assemble ActionReport"]
    Tracks["Referenced actor tracks"] --> Assemble
    Coverage["Analyzed / failed intervals and warnings"] --> Assemble
    Audit["Usage, revisions and provenance"] --> Assemble
    Assemble --> Validate["Validate report bounds and references"]
    Validate --> Artifact["Atomically write immutable JSON artifact"]
    Artifact --> Publish["Transaction: publish artifact pointer,<br/>checksum, result rows and job status"]
    Publish --> DB["SQLite relational records"]
    Publish --> API["Result available through API"]
    Stream["Live session emissions"] --> Events["Persist stream events / JSONL records"]
    Events --> StreamAPI["Session and incremental-event API"]
```

### Main data contracts

| Contract | Important fields | Purpose |
|---|---|---|
| `VideoAsset` | ID, owner, hash, managed path, metadata | Stable media reference |
| `FrameRecord` | Frame ID, PTS, time, index, hash, transform | Traceable model input |
| `ActionPrediction` | Label, start/end, confidence, evidence, actor IDs | Temporal action result |
| `ActorTrack` | Actor ID, association status, observations | Sparse actor evidence |
| `ActionReport` | Schema version, results, coverage, warnings, usage, provenance, revisions | Complete analysis record |
| Stream event | Event ID, revision, state, epoch, prediction | Incrementally evolving live result |

### Logical relationship view

```mermaid
erDiagram
    VIDEOS ||--o{ JOBS : analyzed_by
    JOBS ||--o{ ACTION_PREDICTIONS : produces
    JOBS ||--o{ ACTOR_TRACKS : produces
    JOBS ||--o{ JOB_EVENTS : records
    ACTION_PREDICTIONS ||--o{ ACTION_ACTORS : links
    ACTOR_TRACKS ||--o{ ACTION_ACTORS : participates_in
    ACTOR_TRACKS ||--o{ SPATIAL_DETECTIONS : contains
    STREAM_SESSIONS ||--o{ STREAM_EVENTS : records
```

SQLite stores structured metadata and relations; local storage holds media, JSON reports, cached responses, and supporting artifacts. Report provenance includes media hash, prompt/configuration fingerprints, model information, sampling manifests, and elapsed time.

**Code map:** `schemas.py`, `storage/models.py`, `repository.py`, `artifacts.py`.

**Say in class:** “A result includes both the prediction and enough processing context to explain how it was produced.”

## 13. LLD — browser visualization and result delivery

### Responsibility

Turn structured predictions into evidence a user can inspect.

```mermaid
flowchart LR
    Submit["Upload + query + analysis options"] --> Job["Receive job ID"]
    Job --> Progress["Poll stage, activity and status"]
    Progress --> Report["Fetch completed or partial report"]
    Report --> List["Action list and confidence"]
    Report --> Timeline["Seekable action timeline"]
    Report --> Boxes["Observed actor-box inspection"]
    Timeline --> Video["Seek video to action time"]
    Boxes --> Video
    Session["Existing stream session ID"] --> Poll["Poll events and latest preview"]
    Poll --> Live["Live session view"]
```

### Technical gist

- The browser uploads media, submits queries, and displays processing progress.
- Action start/end times drive timeline navigation and video seeking.
- Observed boxes expose spatial evidence at sampled timestamps.
- A partial report can still display valid predictions alongside warnings and incomplete coverage.
- Stream views poll persisted revisions and the latest preview.
- Provider API keys stay on the backend; shared deployments can use application bearer tokens for API access.

**Code map:** `web/viewer.html`, `api/routes.py`, `visualization.py`.

**Say in class:** “The viewer lets us jump from a prediction directly to the video evidence rather than presenting labels without context.”

## 14. LLD — evaluation and operational controls

### Evaluation flow

```mermaid
flowchart LR
    Videos["Evaluation videos and queries"] --> Run["Run configured experiment"]
    Run --> Reports["Prediction reports"]
    Reports --> Match["Match predictions to annotated ground truth"]
    Truth["Independent ground-truth annotations"] --> Match
    Match --> Recognition["Recognition: precision, recall and F1"]
    Match --> Temporal["Temporal: AP / mAP at tIoU thresholds<br/>and boundary error"]
    Match --> Spatial["Sparse joint metric:<br/>visible IoU and localization coverage"]
    Run --> Usage["Calls, tokens and elapsed time"]
```

Evaluation compares predictions against independent annotations. It measures recognition, temporal localization, and a project-defined sparse joint spatial/temporal metric. Operational measurements help compare accuracy with inference cost and latency. Scores require actual experiments; mock/demo outputs do not establish recognition accuracy.

### Controls across the pipeline

| Concern | Implemented mechanism | Why it matters |
|---|---|---|
| Provider limits | Shared SQLite quota reservations and cooldown | Coordinates worker demand on the host |
| Bounded execution | Timeouts, calls, rounds, frame/byte caps, optional spend budget | Prevents runaway work |
| Failure recovery | Cached/saved responses, checkpoints, leases | Retains progress and reduces repeated inference |
| Retry policy | Bounded retries or approval-based stopping, depending on configuration | Makes repeated model requests explicit |
| Access control | Owner-scoped resources and optional bearer authentication | Controls access to media and results |
| Observability | Job activity, worker heartbeat, coverage, usage and warnings | Explains incomplete or stalled processing |
| Retention | Cleanup worker and retention metadata | Bounds retained artifacts and records |

**Code map:** `evaluation/`, `inference/multimodal/limits.py`, `workers/cleanup.py`, `telemetry.py`.

**Say in class:** “We evaluate recognition quality separately from system reliability: a well-formed report is not automatically an accurate prediction.”

## 15. End-to-end example for the presentation

**Illustrative scenario:** a 60-second classroom video and the query “Find a person raising their hand.”

1. **Ingest:** copy and inspect the video; assign a video ID and preserve its metadata/hash.
2. **Schedule:** save the query and analysis options as a durable job; return its ID.
3. **Prepare:** with the default window profile, analyze 0–30 s, 25–55 s, and 50–60 s using coarse frame samples.
4. **Analyze:** send each window's frames, timestamps, query, and expected schema to the configured provider.
5. **Validate:** reject invalid times, unknown frame references, and malformed responses.
6. **Consolidate:** filter proposals and remove evidence-supported duplicates; optionally stitch compatible continuations.
7. **Refine:** inspect additional frames around a candidate's start/end and accept supported boundary updates.
8. **Localize:** if enabled, sample the final action interval and associate observed actor boxes.
9. **Publish:** save predictions, evidence, coverage, warnings, usage, and provenance.
10. **Present:** select an action in the timeline, seek the source video, and inspect its observed actor box.

An illustrative outcome might be “raising hand, 12.4–15.8 s.” The actual action, time bounds, actor boxes, and confidence must come from a real run.

## 16. Suggested PPT structure

Use the HLD as the opening architecture slide. Each later subsystem section can supply a diagram slide with three or four selected technical points; use the “Say in class” line as speaker notes.

| Slide | Title | Main visual / content |
|---|---|---|
| 1 | Problem and project objective | What, when, and where |
| 2 | Whole-system HLD | Section 2 diagram |
| 3 | Input and ingestion | Video, live source, and query |
| 4 | Processing services | API–queue–worker sequence |
| 5 | Video preparation | PTS, windows, coarse/fine sampling |
| 6 | Multimodal AI analysis | Prompt, frames, provider interface |
| 7 | Parsing and validation | Evidence contract |
| 8 | Temporal localization | Consolidation and tIoU |
| 9 | Bounded refinement | Supported updates and stopping |
| 10 | Spatial localization | Observed boxes and association |
| 11 | Live-stream architecture | Ring, latest window, revisions |
| 12 | Storage and viewer | Report contracts and inspection |
| 13 | Evaluation and design tradeoffs | Accuracy, coverage, latency, cost |
| 14 | Example and takeaway | End-to-end classroom scenario |

For a shorter talk, combine slides 7–9 and combine slides 12–13.

## 17. Key tradeoffs and likely classroom questions

| Question | Presentation answer |
|---|---|
| Why sample frames? | Sending every frame would increase input size and cost; coarse/fine sampling concentrates detail where useful. Brief actions may still be missed. |
| Why overlapping windows? | They preserve context near window boundaries and support continuity checks, at the cost of repeated evidence. |
| Why a multimodal model? | It interprets natural-language queries together with images without requiring an application-specific fixed action taxonomy. |
| Is it real time? | Live capture and preview are independent of inference; inference delay depends on model speed, quotas, and configuration. |
| Does it track every person continuously? | It associates sparse observed boxes. Continuous tracking and reliable cross-camera identity are outside the current implementation. |
| Can validation prevent all wrong answers? | It prevents malformed or inconsistent results; semantic mistakes still require evaluation against ground truth. |
| What if one window fails? | Failed coverage is retained explicitly; usable results can be published as partial instead of silently treating the window as action-free. |
| Why separate the worker? | Analysis can outlast HTTP requests; durable jobs retain status and support recovery. |
| Can another model be added? | A new adapter can implement the common multimodal interface and satisfy the same local output/evidence contracts. |

## 18. Repository navigation

All source paths below are relative to `src/shar/`.

| Architecture area | Source location |
|---|---|
| API and access | `api/` |
| Task entry points | `cli.py` |
| Ingestion and preparation | `video/` |
| End-to-end file orchestration | `inference/pipeline.py` |
| Provider integration and limits | `inference/multimodal/` |
| Prompt construction | `inference/prompts.py` and repository `prompts/` |
| Parsing and contracts | `inference/validation.py`, `schemas.py` |
| Temporal processing | `inference/temporal/`, `inference/refinement.py` |
| Spatial processing | `inference/spatial/` |
| Durable execution | `workers/` |
| Persistence | `storage/` |
| Browser | `web/viewer.html` |
| Independent metrics | `evaluation/` |

Related references: [Architecture](architecture.md), [API guide](api.md), [Operations](operations.md), and [Research protocol](research_protocol.md).
