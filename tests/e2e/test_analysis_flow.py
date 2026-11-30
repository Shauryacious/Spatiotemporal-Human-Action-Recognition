from fastapi.testclient import TestClient

from shar.api.app import create_app
from shar.workers.runner import Worker


async def test_upload_to_result(settings, media):
    client = TestClient(create_app(settings))
    with (media / "cfr.mp4").open("rb") as f:
        response = client.post("/videos", files={"file": ("video.mp4", f, "video/mp4")})
    assert response.status_code == 201, response.text
    body = {
        "video_id": response.json()["video_id"],
        "prompt": "find walking",
        "enable_refinement": False,
    }
    response = client.post("/localize", json=body, headers={"Idempotency-Key": "abc"})
    assert response.status_code == 202, response.text
    job = response.json()["job_id"]
    assert (
        client.post("/localize", json=body, headers={"Idempotency-Key": "abc"}).json()["job_id"]
        == job
    )
    assert client.get("/results/" + job).status_code == 409
    assert await Worker(settings).once()
    result = client.get("/results/" + job)
    assert result.status_code == 200, result.text
    assert result.json()["status"] == "succeeded"
    assert client.get("/ready").status_code == 200
    assert client.get("/").status_code == 200
    assert (
        client.get(
            "/videos/" + body["video_id"] + "/content", headers={"Range": "bytes=0-99"}
        ).status_code
        == 206
    )


async def test_track_uses_supplied_region(settings, asset):
    from shar.inference.multimodal.mock import MockModel
    from shar.schemas import ActorTrack, BBox, ModelPayload, SpatialDetection

    seen = []

    def response(request):
        seen.append(request.task)
        f = request.frames[0]
        return ModelPayload(
            tracks=[
                ActorTrack(
                    samples=[
                        SpatialDetection(
                            frame_id=f.frame_id,
                            frame_index=f.frame_index,
                            timestamp_sec=f.timestamp_sec,
                            bbox=BBox(x=0.1, y=0.1, width=0.2, height=0.4),
                        )
                    ]
                )
            ]
        )

    app = create_app(settings)
    app.state.repo.add_video(asset)
    client = TestClient(app)
    submitted = client.post(
        "/track", json={"video_id": asset.id, "prompt": "walking person", "interval": [1.0, 2.0]}
    )
    assert submitted.status_code == 202, submitted.text
    await Worker(settings, model_factory=lambda _: MockModel(responses=[response])).once()
    result = client.get("/results/" + submitted.json()["job_id"])
    assert result.status_code == 200, result.text
    assert seen == ["spatial"]
    assert result.json()["predictions"][0]["start_sec"] == 1.0
    assert result.json()["tracks"]


async def test_disabling_refinement_disables_both_boundary_passes(settings, asset):
    from shar.inference.multimodal.mock import MockModel

    app = create_app(settings)
    app.state.repo.add_video(asset)
    client = TestClient(app)
    response = client.post(
        "/localize",
        json={
            "video_id": asset.id,
            "prompt": "visible actions",
            "enable_refinement": False,
            "enable_spatial": False,
        },
    )
    assert response.status_code == 202
    job_id = response.json()["job_id"]
    model = MockModel(demo=True)
    await Worker(settings, model_factory=lambda _: model).once()
    result = client.get("/results/" + job_id)
    assert result.status_code == 200
    assert result.json()["predictions"]
    assert model.calls == result.json()["usage"]["model_calls"] == 1
    activity = client.get("/jobs/" + job_id).json()["activity"]
    assert not any(e["details"].get("stage") == "refinement" for e in activity)


def test_benchmark_publication_and_downloads(settings, tmp_path):
    from shar.evaluation.charades import LIVE, fixed_rows, paired, publish, score

    folder = tmp_path / "charades_benchmark" / "test-cohort"
    folder.mkdir(parents=True)
    query = dict(query_id="q0001", video="V", query="walk", duration_sec=10, truth=[2, 4])
    rows = [*fixed_rows([query]), score(query, LIVE[0], "failed", None, model_calls=1)]
    rows.append(score(query, LIVE[1], "pending", None))
    report = publish(folder, {"run_id": "test-cohort"}, rows, [])
    assert [r["issue"] for r in report["rows"]] == [
        "Temporal IoU below 0.50",
        "Temporal IoU below 0.50",
        "Run failed · No interval returned",
        "Awaiting run",
    ]
    assert report["methods"][2]["recall"]["0.5"]["rate"] == 0
    assert report["methods"][3]["recall"]["0.5"]["rate"] is None
    assert report["paired"] is None
    finished = [*rows[:-1], score(query, LIVE[1], "partial", [2, 4], model_calls=2)]
    assert paired(finished)["improved"] == 1

    client = TestClient(create_app(settings, analysis_root=tmp_path))
    assert client.get("/benchmark").status_code == 200
    assert client.get("/api/benchmark").json() == {"runs": ["test-cohort"]}
    assert client.get("/api/benchmark/test-cohort").json() == report
    for name in ("measurements.csv", "report.html"):
        response = client.get(f"/api/benchmark/test-cohort/download/{name}")
        assert response.status_code == 200
        assert "attachment;" in response.headers["content-disposition"]
    assert client.get("/api/benchmark/test-cohort/download/plan.json").status_code == 404
