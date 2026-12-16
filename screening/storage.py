"""Encrypted, versioned case snapshots with optimistic concurrency in SQLite."""
import json
import os
import secrets
from datetime import datetime, timezone, timedelta
from pathlib import Path
from uuid import uuid4

from cryptography.fernet import Fernet
from sqlalchemy import create_engine, text

ROOT = Path(os.environ.get("SCREENING_DATA", ".local")).resolve()
ROOT.mkdir(parents=True, exist_ok=True)


def local_secret(name, factory):
    path = ROOT / name
    if not path.exists():
        # Publish only a complete secret; concurrent initializers keep the winner.
        temporary = ROOT / str(uuid4())
        fd = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(factory())
        try:
            if os.name == "nt":
                os.rename(temporary, path)
            else:
                os.link(temporary, path)
        except FileExistsError:
            pass
        finally:
            temporary.unlink(missing_ok=True)
    return path.read_bytes()


cipher = Fernet(local_secret("storage.key", Fernet.generate_key))
engine = create_engine("sqlite:///" + (ROOT / "cases.sqlite").as_posix(), connect_args={"timeout": 20})


def password(role):
    return os.environ.get(f"SCREENING_{role.upper()}_PASSWORD") or local_secret(
        role + ".password", lambda: secrets.token_urlsafe(18).encode()
    ).decode()


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def migrate():
    with engine.begin() as db:
        version = db.exec_driver_sql("PRAGMA user_version").scalar_one()
        if version > 2:
            raise RuntimeError("Database schema requires a newer workstation.")
        if version == 0:
            for statement in (
                "CREATE TABLE IF NOT EXISTS cases (id TEXT PRIMARY KEY, version INTEGER NOT NULL, created_at TEXT NOT NULL, status TEXT NOT NULL)",
                "CREATE TABLE IF NOT EXISTS snapshots (case_id TEXT, version INTEGER, body BLOB NOT NULL, PRIMARY KEY(case_id,version))",
                "CREATE TABLE IF NOT EXISTS audit (case_id TEXT, version INTEGER, at TEXT, actor TEXT, action TEXT)",
                "CREATE TABLE IF NOT EXISTS attempts (case_id TEXT, request_id TEXT, version INTEGER, PRIMARY KEY(case_id, request_id))",
                "PRAGMA user_version=1",
            ):
                db.exec_driver_sql(statement)

        if version < 2:
            db.exec_driver_sql(
                "CREATE TABLE IF NOT EXISTS verifications (case_id TEXT, actor TEXT, id TEXT, state TEXT NOT NULL, "
                "PRIMARY KEY(case_id, actor, id))"
            )
            db.exec_driver_sql("PRAGMA user_version=2")


class VerificationCancelled(Exception):
    pass


def settle_verification(db, cid, actor, verification_id, state):
    # The first writer wins, including when cancellation arrives before the upload.
    params = dict(cid=cid, actor=actor, id=str(verification_id), state=state)
    db.execute(text("INSERT OR IGNORE INTO verifications VALUES (:cid,:actor,:id,:state)"), params)
    return db.execute(text("SELECT state FROM verifications WHERE case_id=:cid AND actor=:actor AND id=:id"), params).scalar_one()


def cancel_verification(cid, actor, verification_id):
    with engine.begin() as db:
        return settle_verification(db, cid, actor, verification_id, "cancelled")


def check_verification(cid, actor, verification_id):
    with engine.connect() as db:
        state = db.execute(text("SELECT state FROM verifications WHERE case_id=:c AND actor=:a AND id=:i"),
                           dict(c=cid, a=actor, i=str(verification_id))).scalar()
    if state == "cancelled":
        raise VerificationCancelled()


class Stale(Exception):
    pass


def audit(db, cid, version, actor, action):
    db.execute(text("INSERT INTO audit VALUES (:c,:v,:t,:a,:e)"),
               dict(c=cid, v=version, t=now(), a=actor, e=action))


def insert_snapshot(db, case):
    payload = cipher.encrypt(json.dumps(case, ensure_ascii=False).encode())
    db.execute(text("INSERT INTO snapshots VALUES (:c,:v,:p)"),
               dict(c=case["id"], v=case["version"], p=payload))


def create(actor, score):
    case = dict(id="C-" + uuid4().hex[:10].upper(), version=1, created_at=now(),
                status="Open", documents=[], findings=[], score=score, decisions=[])
    with engine.begin() as db:
        db.execute(text("INSERT INTO cases VALUES (:id,:version,:created_at,:status)"), case)
        insert_snapshot(db, case)
        audit(db, case["id"], 1, actor, "Case opened")
    return case["id"]


def cases(view="history"):
    with engine.connect() as db:
        if view == "history":
            return [dict(row) for row in db.execute(text("SELECT * FROM cases ORDER BY rowid DESC")).mappings()]
        # A reviewed case's latest decision distinguishes escalations from requests for further review.
        rows = db.execute(text(
            "SELECT c.*, s.body FROM cases c LEFT JOIN snapshots s "
            "ON c.status='Reviewed' AND s.case_id=c.id AND s.version=c.version ORDER BY c.rowid DESC"
        )).mappings()
        selected = []
        for row in rows:
            summary = dict(row)
            body = summary.pop("body")
            decisions = json.loads(cipher.decrypt(body))["decisions"] if body else []
            disposition = decisions[-1]["disposition"] if decisions else None
            if (view == "flagged" and disposition == "Escalate") or (
                view == "pending" and (summary["status"] == "Open" or disposition == "Needs review")
            ):
                selected.append(summary)
        return selected


def read(cid):
    with engine.connect() as db:
        row = db.execute(text("SELECT body FROM snapshots JOIN cases ON cases.id=case_id AND cases.version=snapshots.version WHERE case_id=:c"), {"c":cid}).scalar()
    if row is None:
        raise KeyError(cid)
    return json.loads(cipher.decrypt(row))


def events(cid):
    with engine.connect() as db:
        return [dict(row) for row in db.execute(text("SELECT at,actor,action,version FROM audit WHERE case_id=:c ORDER BY rowid"), {"c":cid}).mappings()]


def committed(cid, request_id):
    with engine.connect() as db:
        return db.execute(text("SELECT version FROM attempts WHERE case_id=:c AND request_id=:r"),
                          dict(c=cid,r=request_id)).scalar()


def save(case, expected, actor, actions, request_id=None, verification_id=None):
    with engine.begin() as db:
        if verification_id and settle_verification(db, case["id"], actor, verification_id, "finished") == "cancelled":
            raise VerificationCancelled()
        updated = db.execute(text("UPDATE cases SET version=version+1,status=:s WHERE id=:c AND version=:v"),
                             dict(c=case["id"],v=expected,s=case["status"]))
        if updated.rowcount != 1:
            raise Stale()
        case["version"] = expected + 1
        insert_snapshot(db, case)
        for action in actions:
            audit(db, case["id"], case["version"], actor, action)
        if request_id:
            db.execute(text("INSERT INTO attempts VALUES (:c,:r,:v)"),dict(c=case["id"],r=request_id,v=case["version"]))


def expire():
    days = max(1, int(os.getenv("SCREENING_RETENTION_DAYS", "30")))
    cutoff = (datetime.now(timezone.utc)-timedelta(days=days)).isoformat(timespec="seconds")
    with engine.begin() as db:
        for table in ("attempts", "snapshots", "audit", "verifications"):
            db.execute(text(f"DELETE FROM {table} WHERE case_id IN (SELECT id FROM cases WHERE created_at<:t)"), {"t":cutoff})
        return db.execute(text("DELETE FROM cases WHERE created_at<:t"), {"t":cutoff}).rowcount
