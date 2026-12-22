from io import BytesIO
from threading import Event
import time
from uuid import uuid4

import pytest
from PIL import Image
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from screening import pipeline_bridge as bridge, storage
from screening.api import app, failures
from screening.assessment import assess, decide
from screening.layout_views import inspect_layout
from screening.ssim_reports import synthetic


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(
        storage, "engine", create_engine("sqlite:///" + str(tmp_path / "test.sqlite"))
    )
    monkeypatch.setenv("SCREENING_REVIEWERS", "reviewer,second")
    for name in ("reviewer", "second", "admin"):
        monkeypatch.setenv("SCREENING_" + name.upper() + "_PASSWORD", "test")
    failures.clear()
    with TestClient(app) as c:
        login(c)
        yield c
    failures.clear()


def login(c, u="reviewer"):
    assert (
        c.post("/api/login", json={"username": u, "password": "test"}).status_code
        == 200
    )


def create(c):
    return "/api/cases/" + c.post("/api/cases").json()["id"]


def png(size=(240, 140), color="white"):
    stream = BytesIO()
    Image.new("RGB", size, color).save(stream, format="PNG")
    return stream.getvalue()


def submit(c, path, v=1, **kwargs):
    return c.post(
        path,
        files={"front": ("x.png", png())},
        data={"doc_type": "pan", "version": v, **kwargs},
    )


def wait(c, url):
    for _ in range(200):
        row = c.get(url).json()
        if row["state"] != "running":
            return row["state"]
        time.sleep(0.025)
    pytest.fail("job timed out")


def test_revocation_expiration_rate_and_ownership(client):
    path = create(client)
    original = client.cookies.get("folio_session")
    client.post("/api/logout")
    client.cookies.set("folio_session", original)
    assert client.get(path).status_code == 401
    client.cookies.clear()
    login(client, "second")
    assert client.get(path).status_code == 404
    assert not client.get("/api/cases").json()
    assert submit(client, path + "/jobs/" + str(uuid4())).status_code == 404
    login(client, "admin")
    assert client.get(path).status_code == 200
    with storage.engine.begin() as db:
        db.exec_driver_sql("UPDATE sessions SET expires=0")
    assert client.get(path).status_code == 401
    for _ in range(8):
        assert (
            client.post(
                "/api/login", json={"username": "reviewer", "password": "bad"}
            ).status_code
            == 401
        )
    assert (
        client.post(
            "/api/login", json={"username": "reviewer", "password": "bad"}
        ).status_code
        == 429
    )


def test_admission_and_limits(client):
    url = create(client) + "/jobs/" + str(uuid4())

    def post(files, kind="pan"):
        return client.post(
            url, files=files, data={"doc_type": kind, "version": "1"}
        ).status_code

    one = ("front", ("x.png", png()))
    assert post([one, one]) == 400
    assert post([one, ("another", one[1])]) == 400
    assert post([one], "aadhaar") == 400
    assert post([one, ("back", one[1])], "aadhaar") == 400
    assert post([one, ("back", one[1])]) == 400
    assert post({"front": ("x.tiff", png())}) == 400
    assert post({"front": ("x.svg", b"<svg/>")}) == 400
    assert post({"front": ("x.png", b"not-an-image")}) == 400
    assert post({"front": ("x.png", png((8300, 100)))}) == 400
    assert post({"front": ("x.png", b"x" * (10 * 1024**2 + 1))}) == 413
    assert (
        client.post(
            url, content=b"", headers={"Content-Length": "22000000"}
        ).status_code
        == 413
    )


def test_verdict_missing_partial_and_untrusted_evidence():
    q = [
        dict(
            label="front",
            is_blurry=False,
            laplacian_var=99,
            threshold=45,
            resolution="100 × 80",
            message="Sharp.",
        )
    ]
    layout = [dict(status="UNCERTAIN", explanation="Provisional", masked=0.1)]
    raw = dict(
        qr={"decoded": True, "format": "v2", "comparisons": {"name": "MATCH"}},
        fields={"name": {}},
        face={"combined": 0.1, "status": "UNCERTAIN"},
    )
    a = assess("pan", q, raw, layout)
    checks = {c.id: c.status for c in a.checks}
    assert a.verdict == "MANUAL_REVIEW"
    assert (
        checks["signature"] == "UNAVAILABLE"
        and checks["face"] == checks["printed"] == "UNCERTAIN"
    )
    assert decide([]).verdict != "CHECKS_PASSED"
    assert assess("pan", q, {}, layout).verdict == "VERIFICATION_UNAVAILABLE"
    raw["qr"]["verified"] = False
    assert assess("pan", q, raw, layout).verdict == "DISCREPANCY_DETECTED"
    raw["qr"]["format"] = "XML_QR"
    assert assess("pan", q, raw, layout).verdict == "MANUAL_REVIEW"
    raw["face"] = {"combined": 0.1, "status": "DIFFERENT_PERSON_LIKELY"}
    mismatch = assess("pan", q, raw, layout)
    assert mismatch.verdict == "TAMPERED" and mismatch.rejected
    assert next(c for c in mismatch.checks if c.id == "face").status == "FAIL"


def test_job_replay_retry_redaction_version_retention(client, monkeypatch):
    path = create(client)
    job = str(uuid4())
    url = path + "/jobs/" + job
    monkeypatch.setattr(
        bridge,
        "run_ocr_stage",
        lambda *a, **kw: ({"fields": {}, "raw": "TEST_SECRET"}, "local"),
    )
    assert submit(client, url).status_code == 202
    assert wait(client, url) == "completed"
    assert submit(client, url).status_code == 202
    first = client.get(path).json()
    assert (
        len(first["screenings"]) == 1
        and len(first["screenings"][0]["assessment"]["stages"]) == 13
    )
    assert "TEST_SECRET" not in str(first) and "data:image" not in str(first)
    layers = client.get(url + "/layers").json()
    assert any(layer["id"] == "original_front" for layer in layers)
    assert client.get(url + "/layers").json() == layers

    def fail(*a, **kw):
        raise RuntimeError("TEST_SECRET")

    monkeypatch.setattr(bridge, "run_ocr_stage", fail)
    next_url = path + "/jobs/" + str(uuid4())
    assert submit(client, next_url, 2, retry=job).status_code == 202
    assert wait(client, next_url) == "failed"
    case = client.get(path).json()
    assert case["screenings"][0] == first["screenings"][0]
    assert case["screenings"][1]["assessment"]["verdict"] == "PROCESSING_FAILED"
    data = dict(version=3, disposition="Needs review", reason="Private note withheld")
    assert client.post(path + "/decisions", json=data).status_code == 200
    assert client.post(path + "/decisions", json=data).status_code == 409
    assert "PROCESSING FAILED" not in client.get(path + "/report?version=2").text
    report = client.get(path + "/report").text
    assert (
        "PROCESSING FAILED" in report
        and "Private note" not in report
        and "TEST_SECRET" not in report
    )
    with storage.engine.begin() as db:
        assert all(
            b"Private note" not in b
            for b in db.exec_driver_sql("SELECT body FROM snapshots").scalars()
        )
        db.exec_driver_sql("UPDATE cases SET created_at='2001-01-01'")
    assert storage.expire() == 1 and not storage.jobs(case["id"])


def test_cancel_and_concurrent_job(client, monkeypatch):
    started, release = Event(), Event()

    def block(*args, **kwargs):
        started.set()
        release.wait(4)
        kwargs["checkpoint"]()
        return {}, "local"

    monkeypatch.setattr(bridge, "run_ocr_stage", block)
    path = create(client)
    url = path + "/jobs/" + str(uuid4())
    try:
        assert submit(client, url).status_code == 202 and started.wait(4)
        assert submit(client, path + "/jobs/" + str(uuid4())).status_code == 409
        assert client.post(url + "/cancel").json()["state"] == "cancelled"
    finally:
        release.set()
    assert not client.get(path).json()["screenings"]


def test_layout_views(tmp_path):
    from tests.test_ssim import make_dataset, run_comparisons, summarize

    out = tmp_path / "profiles"
    original = make_dataset(tmp_path)
    inv, rows, index = run_comparisons(tmp_path, out)
    summarize(out, inv, rows, index)
    assert inspect_layout(original, "pan", out)[0]["status"] == "UNAVAILABLE"
    _, subject = synthetic()
    result, views = inspect_layout(subject, "pan", out)
    assert result["status"] == "UNCERTAIN" and result["threshold"] is None
    assert result["regional"] and result["alignment_confidence"] > 0
    assert {
        "heatmap",
        "binary",
        "boxes",
        "comparison",
        "reference",
        "aligned",
        "contours",
        "similarity",
    } <= views.keys()


def test_failed_only_never_clears(client, monkeypatch):
    path = create(client)
    url = path + "/jobs/" + str(uuid4())

    def fail(*args, **kwargs):
        raise RuntimeError("unavailable")

    monkeypatch.setattr(bridge, "run_ocr_stage", fail)
    assert submit(client, url).status_code == 202
    assert wait(client, url) == "failed"
    login(client, "admin")
    assert (
        client.post(
            path + "/decisions",
            json=dict(version=2, disposition="Clear", reason="Manual override"),
        ).status_code
        == 422
    )


def test_migration_preserves_existing_owner_and_snapshot(tmp_path, monkeypatch):
    from screening import rules

    monkeypatch.setattr(
        storage, "engine", create_engine("sqlite:///" + str(tmp_path / "legacy.sqlite"))
    )
    storage.migrate()
    cid = storage.create("reviewer", rules.rollup([], []))
    before = storage.read(cid)
    with storage.engine.begin() as db:
        db.exec_driver_sql("DROP TABLE jobs")
        db.exec_driver_sql("DROP TABLE sessions")
        db.exec_driver_sql("PRAGMA user_version=2")
    storage.migrate()
    storage.migrate()
    assert storage.owner(cid) == "reviewer"
    assert storage.read(cid) == before == storage.snapshot(cid, 1)
    assert storage.jobs(cid) == []


def test_conclusive_evidence_requires_every_gate():
    q = [
        dict(
            label="front",
            is_blurry=False,
            laplacian_var=99,
            threshold=45,
            resolution="1200 × 740",
            message="Sharp.",
        )
    ]
    layout = [dict(alignment_confidence=0.9, status="PASS", explanation="Test profile")]
    fields = {"pan_number": {}, "name": {}, "dob": {}}
    validation = dict(
        pan_format_ok=True,
        entity_type_valid=True,
        entity_type="P",
        dob_valid=True,
        name_format_ok=True,
        pan_char5_matches_name=True,
    )
    verified = dict(
        decoded=True,
        format="v2",
        verified=True,
        comparisons={"pan": "MATCH", "name": "MATCH", "dob_or_doi": "MATCH"},
    )
    face = dict(combined=0.8, calibrated=True, status="SAME_PERSON_LIKELY")
    evidence = dict(
        sides=dict(front="PAN"),
        fields=fields,
        validation=validation,
        qr=verified,
        face=face,
    )
    result = assess("pan", q, evidence, layout)
    assert result.verdict == "CHECKS_PASSED"
    for check in result.checks:
        if check.required:
            assert (
                decide([c for c in result.checks if c != check]).verdict
                != "CHECKS_PASSED"
            )
    face["calibrated"] = False
    assert assess("pan", q, evidence, layout).verdict == "MANUAL_REVIEW"
    verified["verified"] = None
    assert assess("pan", q, evidence, layout).verdict == "MANUAL_REVIEW"


def test_admin_override_requires_a_reason(client, monkeypatch):
    path = create(client)
    url = path + "/jobs/" + str(uuid4())
    monkeypatch.setattr(
        bridge, "run_ocr_stage", lambda *a, **kw: ({"fields": {}}, "local")
    )
    assert submit(client, url).status_code == 202
    assert wait(client, url) == "completed"
    data = dict(version=2, disposition="Clear", reason="Verified independently")
    assert client.post(path + "/decisions", json=data).status_code == 403
    login(client, "admin")
    assert (
        client.post(path + "/decisions", json={**data, "reason": "   "}).status_code
        == 422
    )
    assert (
        client.post(
            path + "/decisions", json={**data, "reason": "ABCPS1234K"}
        ).status_code
        == 422
    )
    assert client.post(path + "/decisions", json=data).status_code == 200
    case = client.get(path).json()
    assert case["events"][-1]["action"] == "Administrator override recorded"
    assert case["decisions"][-1]["actor"] == "admin"
    assert data["reason"] not in client.get(path + "/report").text


def aadhaar_evidence():
    return dict(
        fields={
            k: {"confidence": 0.92, "side": "front"}
            for k in ("name", "dob", "gender", "last4")
        },
        qr=dict(
            decoded=True,
            format="SECURE_QR",
            side="back",
            comparisons={k: "MATCH" for k in ("name", "dob", "gender", "last4")},
        ),
        sides={"front": "FRONT", "back": "BACK"},
    )


def evaluate_aadhaar(data):
    quality = [
        dict(
            label=side,
            is_blurry=False,
            laplacian_var=180,
            threshold=45,
            resolution="1000 × 600",
            message="Clear.",
        )
        for side in ("front", "back")
    ]
    layouts = [dict(status="UNAVAILABLE", explanation="No reference.")] * 2
    return assess("aadhaar", quality, data, layouts)


@pytest.mark.parametrize("field", ["name", "dob", "gender", "last4"])
def test_any_aadhaar_mismatch_rejects(field):
    data = aadhaar_evidence()
    data["qr"]["comparisons"][field] = "MISMATCH"
    result = evaluate_aadhaar(data)
    assert result.rejected and result.verdict == "DISCREPANCY_DETECTED"
    assert result.stages[9].status == result.stages[12].status == "FAIL"
    row = next(r for r in result.comparison if r.key == field)
    assert row.outcome == "MISMATCH" and row.label.lower() in result.explanation.lower()
    assert row.confidence == 0.92 and row.side == "front"


def test_incomplete_invalid_or_undecoded_is_not_mismatch():
    data = aadhaar_evidence()
    data["qr"]["metadata"] = {"dob": {"year_only": True}}
    result = evaluate_aadhaar(data)
    assert not result.rejected and result.comparison[1].basis == "Year only"
    assert result.verdict == "MANUAL_REVIEW"
    for outcome in ("MISSING", "INVALID"):
        data["qr"]["comparisons"]["dob"] = outcome
        result = evaluate_aadhaar(data)
        assert result.stages[9].status == "UNCERTAIN" and not result.rejected
    data["qr"]["decoded"] = False
    data["qr"]["comparisons"]["dob"] = "MISMATCH"
    result = evaluate_aadhaar(data)
    assert result.stages[9].status == "UNAVAILABLE" and not result.rejected


def test_aadhaar_rejected_job_history_and_private_comparison(client, monkeypatch):
    path = create(client)
    data = aadhaar_evidence()
    data["qr"]["comparisons"]["name"] = "MISMATCH"
    data["review_values"] = {
        "name": {"ocr": "FICTIONAL FIRST", "qr": "FICTIONAL SECOND"}
    }
    monkeypatch.setattr(bridge, "run_ocr_stage", lambda *a, **kw: (dict(data), "local"))
    url = path + "/jobs/" + str(uuid4())
    files = {"front": ("front.png", png()), "back": ("back.png", png(color="blue"))}
    assert (
        client.post(
            url, files=files, data={"version": "1", "doc_type": "aadhaar"}
        ).status_code
        == 202
    )
    assert wait(client, url) == "completed"
    case = client.get(path).json()
    assert case["clearance_blocked"] and case["status"] == "Rejected"
    assert client.get("/api/cases?view=flagged").json()[0]["id"] == case["id"]
    assert (
        "FICTIONAL"
        not in str(case) + str(storage.read(case["id"])) + client.get(url).text
    )
    report = client.get(path + "/report").text
    assert "FICTIONAL" not in report and "REJECTED" in report and "MISMATCH" in report
    assert "Aadhaar field comparison" in report
    clear = dict(version=2, disposition="Clear", reason="Override requested")
    assert client.post(path + "/decisions", json=clear).status_code == 422
    login(client, "admin")
    assert client.post(path + "/decisions", json=clear).status_code == 422
    assert not client.get(url + "/preview").json()["values"]
    login(client)
    response = client.get(url + "/preview")
    assert response.headers["Cache-Control"] == "no-store"
    assert response.json()["values"] == data["review_values"]
    assert client.get(url + "/preview").json()["values"] == response.json()["values"]


def test_only_matching_linked_retry_resolves_rejection():
    from screening.assessment import clearance_blocked

    def entry(key, status, retry=None):
        data = aadhaar_evidence()
        data["qr"]["comparisons"]["name"] = status
        return dict(
            kind="aadhaar",
            id=key,
            retry=retry,
            assessment=evaluate_aadhaar(data).model_dump(),
        )

    history = [entry("a", "MISMATCH"), entry("b", "MATCH"), entry("c", "MISSING", "a")]
    assert clearance_blocked(history)
    assert not clearance_blocked(history + [entry("d", "MATCH", "c")])
    assert history[0]["assessment"]["rejected"]


def test_secondary_ocr_or_postal_pin_conflict_rejects():
    for key in ("pincode", "last4_other"):
        data = aadhaar_evidence()
        data["fields"]["address"] = dict(side="back", confidence=0.91)
        data["qr"]["metadata"] = {
            key: dict(qr_present=True, side="back", confidence=0.91)
        }
        data["qr"]["comparisons"][key] = "MISMATCH"
        result = evaluate_aadhaar(data)
        assert result.rejected
        assert next(c for c in result.checks if c.id == "printed").side == "back"


def test_year_only_retry_cannot_resolve_full_date_discrepancy():
    from screening.assessment import clearance_blocked

    data = aadhaar_evidence()
    data["qr"]["comparisons"]["dob"] = "MISMATCH"
    first = dict(
        kind="aadhaar", id="first", assessment=evaluate_aadhaar(data).model_dump()
    )
    data["qr"]["comparisons"]["dob"] = "MATCH"
    data["qr"]["metadata"] = {"dob": {"year_only": True}}
    retry = dict(
        kind="aadhaar",
        id="retry",
        retry="first",
        assessment=evaluate_aadhaar(data).model_dump(),
    )
    assert clearance_blocked([first, retry])
    data["qr"]["metadata"] = {}
    retry["assessment"] = evaluate_aadhaar(data).model_dump()
    assert not clearance_blocked([first, retry])


def test_persisted_portraits_survive_cache_clear_and_respect_rbac_and_expiry(
    client, monkeypatch
):
    from screening import jobs

    fake_portrait_ocr = "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQABAAD/"
    fake_portrait_qr = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB"

    def fake_pipeline(*args, **kwargs):
        return {
            "layers": [],
            "review_values": {
                "name": {"ocr": "PRIVATE NAME", "qr": "PRIVATE QR"},
                "portrait": {
                    "ocr": fake_portrait_ocr,
                    "qr": fake_portrait_qr,
                    "ocr_source": "Aligned printed face",
                    "bad": "javascript:alert(1)",
                },
            },
            "assessment": evaluate_aadhaar(aadhaar_evidence()).model_dump(),
        }

    monkeypatch.setattr(bridge, "run_ocr_then_ssim", fake_pipeline)
    path = create(client)
    jid = str(uuid4())
    url = path + "/jobs/" + jid
    files = {"front": ("front.png", png()), "back": ("back.png", png(color="blue"))}
    assert (
        client.post(
            url, files=files, data={"version": "1", "doc_type": "aadhaar"}
        ).status_code
        == 202
    )
    assert wait(client, url) == "completed"

    case = client.get(path).json()
    assert "data:image" not in str(case)
    assert "PRIVATE NAME" not in str(case)

    # Simulate server restart / 5-minute TTL eviction.
    with jobs.mutex:
        jobs.cache.clear()
    assert not client.get(url + "/preview").json()["values"]

    resp = client.get(url + "/portraits")
    assert resp.status_code == 200
    assert resp.headers["Cache-Control"] == "no-store"
    portrait = resp.json()["portrait"]
    assert portrait == {
        "ocr": fake_portrait_ocr,
        "qr": fake_portrait_qr,
        "ocr_source": "Aligned printed face",
    }

    # Encrypted at rest inside the portraits table.
    with storage.engine.connect() as db:
        raw_blob = db.exec_driver_sql("SELECT body FROM portraits").scalar_one()
    assert b"data:image" not in raw_blob and b"PRIVATE" not in raw_blob

    # Another reviewer cannot access it; admin can.
    client.cookies.clear()
    login(client, "second")
    assert client.get(url + "/portraits").status_code == 404
    client.cookies.clear()
    login(client, "admin")
    assert client.get(url + "/portraits").json()["portrait"] == portrait

    # Unauthenticated access is rejected.
    client.cookies.clear()
    assert client.get(url + "/portraits").status_code == 401

    # Expired cases also purge persisted portrait rows.
    with storage.engine.begin() as db:
        db.exec_driver_sql("UPDATE cases SET created_at='2001-01-01'")
    assert storage.expire() == 1
    with storage.engine.connect() as db:
        assert db.exec_driver_sql("SELECT count(*) FROM portraits").scalar_one() == 0


def test_queue_order_ignores_report_exports_and_search_matches_labels(
    client, monkeypatch
):
    mismatch_data = aadhaar_evidence()
    mismatch_data["qr"]["comparisons"]["name"] = "MISMATCH"

    calls = 0

    def fake_pipeline(*args, **kwargs):
        nonlocal calls
        calls += 1
        data = mismatch_data if calls == 1 else aadhaar_evidence()
        return {
            "layers": [],
            "review_values": {},
            "assessment": evaluate_aadhaar(data).model_dump(),
        }

    monkeypatch.setattr(bridge, "run_ocr_then_ssim", fake_pipeline)
    files = {"front": ("front.png", png()), "back": ("back.png", png(color="blue"))}

    first_path = create(client)
    first_id = first_path.rsplit("/", 1)[-1]
    first_url = first_path + "/jobs/" + str(uuid4())
    assert (
        client.post(
            first_url, files=files, data={"version": "1", "doc_type": "aadhaar"}
        ).status_code
        == 202
    )
    assert wait(client, first_url) == "completed"

    second_path = create(client)
    second_id = second_path.rsplit("/", 1)[-1]
    second_url = second_path + "/jobs/" + str(uuid4())
    assert (
        client.post(
            second_url, files=files, data={"version": "1", "doc_type": "aadhaar"}
        ).status_code
        == 202
    )
    assert wait(client, second_url) == "completed"

    before = [row["id"] for row in client.get("/api/cases?view=history").json()]
    assert before == [second_id, first_id]

    assert client.get(first_path + "/report").status_code == 200
    after = [row["id"] for row in client.get("/api/cases?view=history").json()]
    assert after == [second_id, first_id]

    assert [row["id"] for row in client.get("/api/cases?view=flagged").json()] == [first_id]
    assert [
        row["id"] for row in client.get("/api/cases?view=history&q=rejected").json()
    ] == [first_id]
    assert [
        row["id"] for row in client.get("/api/cases?view=history&q=disagrees").json()
    ] == [first_id]
