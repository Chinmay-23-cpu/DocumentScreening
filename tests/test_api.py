from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine

from screening import storage, samples, imaging
from screening.api import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "engine", create_engine("sqlite:///" + (tmp_path/"test.sqlite").as_posix()))
    monkeypatch.setenv("SCREENING_REVIEWER_PASSWORD", "test-only-reviewer")
    monkeypatch.setenv("SCREENING_ADMIN_PASSWORD", "test-only-admin")
    with TestClient(app) as client:
        yield client


def sign_in(client, role="reviewer"):
    assert client.post("/api/login",json={"username":role,"password":"test-only-"+role}).status_code == 200


def open_case(client):
    sign_in(client)
    case = client.post("/api/cases").json()
    return "/api/cases/" + case["id"]


def test_access_and_unknown_upload(client):
    assert client.get("/api/cases").status_code == 401
    assert client.get("/api/cases/example/documents/example/preview").status_code == 401
    assert client.post("/api/login",json={"username":"reviewer","password":"incorrect"}).status_code == 401
    path = open_case(client)
    assert client.post("/api/admin/expire").status_code == 403
    assert client.post("/api/cases",headers={"Origin":"http://unrelated.example"}).status_code == 403
    assert client.post(path+"/decisions",json={"version":1,"disposition":"Clear","reason":"Test note"}).status_code == 422
    image = BytesIO()
    Image.new("RGB",(200,200)).save(image,"PNG")
    assert client.post(path+"/upload",files={"file":("test.png",image.getvalue())},data={"version":1}).status_code == 422
    assert client.get(path).json()["version"] == 1
    sign_in(client, "admin")
    assert client.post("/api/admin/expire").status_code == 200


def test_real_upload_retry_review_and_encryption(client):
    path = open_case(client)
    raw = samples.sample_bytes("passport-clean")
    files = {"file":("renamed.png",raw,"image/png")}
    res = client.post(path+"/upload",files=files,data={"version":1})
    assert res.status_code == 200, res.text
    doc = res.json()["documents"][0]
    assert doc["type"] == "Passport" and doc["fields"]["name"]["value"]
    assert client.post(path+"/upload",files=files,data={"version":1}).json()["version"] == 2
    endpoint = path+"/documents/"+doc["id"]
    assert client.get(endpoint+"/preview").status_code == 200
    res = client.patch(endpoint,json={"version":2,"field":"expiry","value":"2038-01-01"})
    changed = res.json()["documents"][0]["fields"]["expiry"]
    assert changed["value"] != changed["reviewer_value"] == "2038-01-01"
    assert client.patch(endpoint,json={"version":2,"field":"expiry","value":"2030-11-11"}).status_code == 409
    res = client.post(endpoint+"/retry",json={"version":3})
    assert res.json()["version"] == 4
    assert len(res.json()["documents"][0]["attempts"]) == 2
    assert client.post(endpoint+"/retry",json={"version":3}).json()["version"] == 4
    note = {"version":4,"disposition":"Needs review","reason":"Confirm the corrected expiry against the printed zone."}
    assert client.post(path+"/decisions",json=note).json()["status"] == "Reviewed"
    assert client.get(path).json()["decisions"][0]["reason"] == note["reason"]
    assert note["reason"] in client.get(path+"/report").text
    assert client.get(path).json()["events"][-1]["action"] == "Redacted report exported"
    with storage.engine.connect() as db:
        snapshots = db.exec_driver_sql("SELECT body FROM snapshots").scalars().all()
    assert len(snapshots) == 5
    assert all(note["reason"].encode() not in s and raw[:8] not in s for s in snapshots)


def test_masked_supporting_document(client):
    path = open_case(client)
    case = client.post(path+"/samples",json={"sample_id":"aadhaar-clean","version":1}).json()
    doc = case["documents"][0]
    assert "XXXX" in doc["fields"]["masked_id"]["value"]
    assert "_sample" not in doc and "mrz" not in doc and not doc["has_preview"]
    assert client.get(path+"/documents/"+doc["id"]+"/preview").status_code == 404
    note = {"version":2,"disposition":"Clear","reason":"1111 2222 3333"}
    rejected = client.post(path+"/decisions",json=note)
    assert rejected.status_code == 422 and note["reason"] not in rejected.text
    assert "DEMO1." not in client.get(path+"/report").text


def test_recoverable_processing_failure(client,monkeypatch):
    path = open_case(client)
    def failure(*_args):
        raise imaging.OCRFailure("Internal diagnostic with synthetic private content")
    with monkeypatch.context() as patch:
        patch.setattr(imaging,"analyze",failure)
        res = client.post(path+"/samples",json={"sample_id":"passport-clean","version":1})
    assert "Internal diagnostic" not in res.text
    doc = res.json()["documents"][0]
    assert doc["attempts"][-1]["state"] == "Failed" and doc["score"]["status"] == "Needs review"
    res = client.post(path+"/documents/"+doc["id"]+"/retry",json={"version":2})
    assert res.json()["documents"][0]["attempts"][-1]["state"] == "Completed"


def test_filename_invariance_type_override_and_masking(client):
    path = open_case(client)
    raw = samples.sample_bytes("passport-clean")
    docs = []
    for version,name in enumerate(["edited-aadhaar.png","clean-visa.png"],1):
        res = client.post(path+"/upload",files={"file":(name,raw)},data={"version":version})
        doc = res.json()["documents"][-1]
        docs.append(doc)
    assert docs[0]["findings"] == docs[1]["findings"]
    assert docs[0]["type"] == docs[1]["type"] == "Passport"
    endpoint = path+"/documents/"+docs[0]["id"]
    im = Image.open(BytesIO(client.get(endpoint+"/preview").content))
    assert len(im.crop((500,240,600,258)).getcolors()) == 1
    assert len(im.crop((70,660,1100,755)).getcolors()) == 1
    changed = client.patch(endpoint,json={"type":"Unknown","version":3}).json()["documents"][0]
    assert changed["type"] == "Unknown" and changed["score"]["status"] == "Needs review"
    assert client.get(endpoint+"/preview").status_code == 404


def test_full_identifier_stays_in_memory():
    from screening.rules import validate_verhoeff
    prefix = "98765432109"
    number = next(prefix+digit for digit in "0123456789" if validate_verhoeff(prefix+digit))
    fields, checksum = imaging._fields([("Identifier: "+number,98,[0,0,240,32])])
    assert checksum is True
    assert number not in repr(fields)
    assert fields["masked_id"]["value"] == "XXXX XXXX "+number[-4:]


class FixtureOCR:
    """Isolated test double. Production requests have no OCR selection parameter."""
    def read(self,pixels,psm=6,alphabet=None):
        return []


def test_ocr_abstains_on_empty_reading():
    doc = imaging.analyze(samples.sample_bytes("passport-clean"),ocr=FixtureOCR())
    assert doc["type"] == "Unknown" and doc["preview"] is None

def test_cancel_stops_running_verification_and_allows_resubmission(client, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from uuid import uuid4

    path = open_case(client)
    job = uuid4()
    endpoint = f"{path}/samples?verification_id={job}"
    body = {"sample_id":"passport-clean", "version":1}
    entered, resume = Event(), Event()

    def running(_data, _override, *, checkpoint):
        entered.set()
        assert resume.wait(10)
        checkpoint()
        pytest.fail("Cancelled verification continued processing")

    with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=1) as pool:
        patch.setattr(imaging, "analyze", running)
        response = pool.submit(client.post, endpoint, json=body)
        try:
            assert entered.wait(10)
            assert client.post(f"{path}/verifications/{job}/cancel").json()["state"] == "cancelled"
        finally:
            resume.set()
        assert response.result(timeout=10).status_code == 410
    assert client.post(endpoint, json=body).status_code == 410
    case = client.get(path).json()
    assert case["version"] == 1 and not case["documents"]
    new_job = uuid4()
    assert client.post(f"{path}/samples?verification_id={new_job}", json=body).status_code == 200
    assert client.post(f"{path}/verifications/{new_job}/cancel").json()["state"] == "finished"
    assert len(client.get(path).json()["documents"]) == 1


def test_cancel_wins_before_failed_attempt_is_saved(client, monkeypatch):
    from uuid import uuid4

    path = open_case(client)
    case = client.post(path+"/samples",json={"sample_id":"passport-clean","version":1}).json()
    job = uuid4()

    def failure_after_cancel(*args, **kwargs):
        storage.cancel_verification(case["id"], "reviewer", job)
        raise imaging.OCRFailure("Interrupted reader")

    monkeypatch.setattr(imaging, "analyze", failure_after_cancel)
    result = client.post(f"{path}/samples?verification_id={job}", json={"sample_id":"visa-clean","version":2})
    assert result.status_code == 410
    assert client.get(path).json() == case
