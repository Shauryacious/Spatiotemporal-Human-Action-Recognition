import json

from fastapi.testclient import TestClient

from shar.api.app import create_app


def test_analysis_page_and_report_precedence(settings, tmp_path):
    client = TestClient(create_app(settings, analysis_root=tmp_path))
    assert 'href="/analysis"' in client.get("/").text
    page = client.get("/analysis")
    assert page.status_code == 200
    assert "No real pilot run yet" in page.text
    assert "MOCK DRY-RUN — NOT MEASURED ACCURACY" in page.text

    endpoint = "/api/analysis-summary"
    assert client.get(endpoint).json()["status"] == "unavailable"
    mock = tmp_path / "mock_dry_run"
    mock.mkdir()
    (mock / "metrics.json").write_text(json.dumps({"schema_version": 1, "is_mock": True}))
    (mock / "analysis_report.pdf").write_bytes(b"%PDF-test")
    result = client.get(endpoint).json()
    assert result["is_mock"] is True
    download = client.get(result["artifacts"]["analysis_report.pdf"])
    assert download.status_code == 200
    assert download.headers["content-type"] == "application/pdf"
    assert client.get("/api/analysis-artifacts/mock/metrics.json").status_code == 404

    real = tmp_path / "pilot_summary"
    real.mkdir()
    (real / "metrics.json").write_text(json.dumps({"schema_version": 1, "is_mock": False}))
    result = client.get(endpoint).json()
    assert result["is_mock"] is False
    assert result["artifacts"] == {}
