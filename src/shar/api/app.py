import hashlib
import json
import os
import re
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from sqlalchemy.exc import SQLAlchemyError

from shar.api.auth import owner
from shar.api.routes import router
from shar.config import load_settings
from shar.errors import SharError
from shar.schemas import ActionReport, uid
from shar.storage.artifacts import LocalArtifacts
from shar.storage.repository import Repository

ANALYSIS_FILES = {
    "b1_b4_comparison.png",
    "latency_tokens.png",
    "demo_timeline_C6INR.png",
    "sota_positioning.png",
    "analysis_report.pdf",
}
ANALYSIS_DIRS = {"pilot": "pilot_summary", "mock": "mock_dry_run"}


class UploadLimit:
    """Reject oversized ASGI bodies before multipart spooling can exhaust disk."""

    def __init__(self, app, limit):
        self.app, self.limit = app, limit

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        limit = self.limit if scope.get("path") == "/videos" else 65536
        if scope.get("path") == "/videos" and scope.get("method") == "POST":
            try:
                owner(Request(scope))
            except SharError as error:
                return await JSONResponse(error.public(uid()), status_code=error.status)(
                    scope, receive, send
                )
        headers = dict(scope.get("headers", []))
        if b"content-length" in headers:
            try:
                oversized = int(headers[b"content-length"]) > limit
            except ValueError:
                oversized = True
            if oversized:
                size_error = SharError(
                    "VIDEO_TOO_LARGE", "Request body exceeds size limit", status=413
                )
                return await JSONResponse(size_error.public(uid()), status_code=413)(
                    scope, receive, send
                )
        size = 0

        async def bounded_receive():
            nonlocal size
            message = await receive()
            size += len(message.get("body", b""))
            if size > limit:
                raise SharError("VIDEO_TOO_LARGE", "Request body exceeds upload limit", status=413)
            return message

        await self.app(scope, bounded_receive, send)


def create_app(settings=None, *, analysis_root: Path | None = None):
    settings = settings or load_settings()
    analysis_root = (analysis_root or Path("outputs")).resolve()
    if settings.auth_mode == "token" and not json.loads(os.environ.get("SHAR_AUTH_TOKENS", "{}")):
        raise ValueError("Token authentication requires SHAR_AUTH_TOKENS")
    app = FastAPI(title="Spatiotemporal Human Action Recognition", version="0.1.0")
    app.state.settings = settings
    app.state.repo = Repository(settings)
    app.state.store = LocalArtifacts(settings.storage_root)
    app.add_middleware(UploadLimit, limit=settings.max_upload_bytes + 65536)

    @app.exception_handler(SharError)
    async def errors(request: Request, error: SharError):
        return JSONResponse(error.public(uid()), status_code=error.status)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, error: RequestValidationError):
        return JSONResponse(
            SharError("INVALID_REQUEST", "Request parameters failed validation").public(uid()),
            status_code=422,
        )

    @app.exception_handler(SQLAlchemyError)
    async def unavailable(request: Request, error: SQLAlchemyError):
        return JSONResponse(
            SharError(
                "PERSISTENCE_UNAVAILABLE", "Persistence is temporarily unavailable", True, 503
            ).public(uid()),
            status_code=503,
        )

    @app.middleware("http")
    async def security_headers(request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/", include_in_schema=False)
    def viewer():
        return FileResponse(
            Path(__file__).parents[1] / "web" / "viewer.html", media_type="text/html"
        )

    @app.get("/analysis", include_in_schema=False)
    def analysis():
        return FileResponse(
            Path(__file__).parents[1] / "web" / "analysis.html", media_type="text/html"
        )

    @app.get("/benchmark", include_in_schema=False)
    def benchmark():
        return FileResponse(
            Path(__file__).parents[1] / "web" / "benchmark.html", media_type="text/html"
        )

    benchmark_root = analysis_root / "charades_benchmark"

    def benchmark_path(run_id, name):
        path = (benchmark_root / run_id / name).resolve()
        if (
            not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", run_id)
            or not path.is_relative_to(benchmark_root)
            or not path.is_file()
        ):
            raise SharError("ARTIFACT_NOT_FOUND", "Benchmark report unavailable", status=404)
        return path

    @app.get("/api/benchmark")
    def benchmark_index():
        return {
            "runs": [
                path.parent.name
                for path in sorted(benchmark_root.glob("*/report.json"))
                if not path.parent.is_symlink()
                and re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", path.parent.name)
            ]
        }

    @app.get("/api/benchmark/{run_id}")
    def benchmark_report(run_id: str):
        return FileResponse(benchmark_path(run_id, "report.json"), media_type="application/json")

    @app.get("/api/benchmark/{run_id}/download/{filename}")
    def benchmark_download(run_id: str, filename: str):
        media = {"report.html": "text/html", "measurements.csv": "text/csv"}
        if filename not in media:
            raise SharError("ARTIFACT_NOT_FOUND", "Benchmark download unavailable", status=404)
        return FileResponse(
            benchmark_path(run_id, filename), media_type=media[filename], filename=filename
        )

    def load_analysis(kind):
        folder = analysis_root / ANALYSIS_DIRS[kind]
        try:
            data = json.loads((folder / "metrics.json").read_text())
            if (
                isinstance(data, dict)
                and data.get("schema_version") == 1
                and data.get("is_mock") is (kind == "mock")
            ):
                return data
        except (OSError, ValueError, UnicodeError):
            pass
        return None

    @app.get("/api/analysis-summary")
    def analysis_summary():
        for kind, directory in ANALYSIS_DIRS.items():
            data = load_analysis(kind)
            if data is not None:
                data["artifacts"] = {
                    name: f"/api/analysis-artifacts/{kind}/{name}"
                    for name in sorted(ANALYSIS_FILES)
                    if (analysis_root / directory / name).is_file()
                }
                return data
        return {"status": "unavailable", "message": "No real pilot run yet"}

    @app.get("/api/analysis-artifacts/{kind}/{name}", include_in_schema=False)
    def analysis_artifact(kind: str, name: str):
        if kind not in ANALYSIS_DIRS or name not in ANALYSIS_FILES or load_analysis(kind) is None:
            raise SharError("ARTIFACT_NOT_FOUND", "Analysis artifact unavailable", status=404)
        path = analysis_root / ANALYSIS_DIRS[kind] / name
        if not path.is_file():
            raise SharError("ARTIFACT_NOT_FOUND", "Analysis artifact unavailable", status=404)
        if path.suffix == ".pdf":
            return FileResponse(path, media_type="application/pdf", filename=name)
        return FileResponse(path, media_type="image/png")

    @app.get("/api/saved-canary", include_in_schema=False)
    def saved_canary(request: Request, media: bool = False):
        identity = owner(request)
        local_hosts = {"localhost", "127.0.0.1", "::1"}
        is_loopback = (
            settings.host in local_hosts
            and request.client is not None
            and request.client.host in local_hosts | {"testclient"}
        )
        identities = set(json.loads(os.environ.get("SHAR_AUTH_TOKENS", "{}")).values())
        if not is_loopback or (settings.auth_mode == "token" and identities != {identity}):
            raise SharError("NOT_FOUND", "The local canary archive is unavailable", status=404)
        folder = analysis_root / "pilot_canary" / "B4" / "0"
        try:
            report = ActionReport.model_validate_json((folder / "results/C6INR.json").read_text())
            frozen = json.loads((folder / "manifest.json").read_text())
            if media:
                clip = analysis_root.parent / "videos_small" / "C6INR.mp4"
                with clip.open("rb") as source:
                    digest = hashlib.file_digest(source, "sha256").hexdigest()
                if digest != report.provenance["video_sha256"]:
                    raise ValueError("Clip checksum differs from the recorded input")
                return FileResponse(clip, media_type="video/mp4")
            return {
                "filename": "C6INR.mp4",
                "video_sha256": report.provenance["video_sha256"],
                "request": {"prompt": frozen["queries"]["C6INR"]},
                "config": frozen["config"],
                "status": report.status,
                "result": report,
            }
        except (OSError, ValueError, KeyError) as exc:
            raise SharError(
                "NOT_FOUND", "The local canary archive is unavailable", status=404
            ) from exc

    app.include_router(router)
    return app
