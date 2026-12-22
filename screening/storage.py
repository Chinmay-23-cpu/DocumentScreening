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
ROOT.mkdir(parents=True, exist_ok=True, mode=0o700)
if ROOT == Path.cwd() / ".local" and not ROOT.is_symlink():
    ROOT.chmod(0o700)
for secret in ("admin.password", "reviewer.password", "storage.key"):
    if (ROOT / secret).exists():
        (ROOT / secret).chmod(0o600)
if not (ROOT / "cases.sqlite").exists():
    (ROOT / "cases.sqlite").touch(mode=0o600, exist_ok=True)
(ROOT / "cases.sqlite").chmod(0o600)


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
    path.chmod(0o600)
    return path.read_bytes()


cipher = Fernet(local_secret("storage.key", Fernet.generate_key))
engine = create_engine(
    "sqlite:///" + (ROOT / "cases.sqlite").as_posix(), connect_args={"timeout": 20}
)


def password(role):
    return (
        os.environ.get(f"SCREENING_{role.upper()}_PASSWORD")
        or local_secret(
            role + ".password", lambda: secrets.token_urlsafe(18).encode()
        ).decode()
    )


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def migrate():
    with engine.begin() as db:
        version = db.exec_driver_sql("PRAGMA user_version").scalar_one()
        if version > 4:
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
        if version < 3:
            db.exec_driver_sql(
                "CREATE TABLE IF NOT EXISTS sessions(id TEXT PRIMARY KEY,actor TEXT,expires REAL)"
            )
            db.exec_driver_sql(
                "CREATE TABLE IF NOT EXISTS jobs(case_id TEXT,id TEXT PRIMARY KEY,actor TEXT,version INTEGER,kind TEXT,retry TEXT,at TEXT,state TEXT,stage INTEGER)"
            )
            db.exec_driver_sql(
                "CREATE UNIQUE INDEX IF NOT EXISTS active_job ON jobs(case_id) WHERE state='running'"
            )
            db.exec_driver_sql("PRAGMA user_version=3")
        if version < 4:
            db.exec_driver_sql(
                "CREATE TABLE IF NOT EXISTS portraits (case_id TEXT NOT NULL, job_id TEXT NOT NULL, body BLOB NOT NULL, "
                "PRIMARY KEY(case_id, job_id))"
            )
            db.exec_driver_sql("PRAGMA user_version=4")


class VerificationCancelled(Exception):
    pass


def settle_verification(db, cid, actor, verification_id, state):
    # The first writer wins, including when cancellation arrives before the upload.
    params = dict(cid=cid, actor=actor, id=str(verification_id), state=state)
    db.execute(
        text("INSERT OR IGNORE INTO verifications VALUES (:cid,:actor,:id,:state)"),
        params,
    )
    return db.execute(
        text(
            "SELECT state FROM verifications WHERE case_id=:cid AND actor=:actor AND id=:id"
        ),
        params,
    ).scalar_one()


def cancel_verification(cid, actor, verification_id):
    with engine.begin() as db:
        return settle_verification(db, cid, actor, verification_id, "cancelled")


def check_verification(cid, actor, verification_id):
    with engine.connect() as db:
        state = db.execute(
            text(
                "SELECT state FROM verifications WHERE case_id=:c AND actor=:a AND id=:i"
            ),
            dict(c=cid, a=actor, i=str(verification_id)),
        ).scalar()
    if state == "cancelled":
        raise VerificationCancelled()


class Stale(Exception):
    pass


def audit(db, cid, version, actor, action):
    db.execute(
        text("INSERT INTO audit VALUES (:c,:v,:t,:a,:e)"),
        dict(c=cid, v=version, t=now(), a=actor, e=action),
    )


def insert_snapshot(db, case):
    payload = cipher.encrypt(json.dumps(case, ensure_ascii=False).encode())
    db.execute(
        text("INSERT INTO snapshots VALUES (:c,:v,:p)"),
        dict(c=case["id"], v=case["version"], p=payload),
    )


def create(actor, score):
    case = dict(
        id="C-" + uuid4().hex[:10].upper(),
        version=1,
        created_at=now(),
        status="Open",
        documents=[],
        findings=[],
        score=score,
        decisions=[],
    )
    with engine.begin() as db:
        db.execute(
            text("INSERT INTO cases VALUES (:id,:version,:created_at,:status)"), case
        )
        insert_snapshot(db, case)
        audit(db, case["id"], 1, actor, "Case opened")
    return case["id"]


def cases(view="history", owner_filter=None):
    from .case_status import summary

    with engine.connect() as db:
        rows = db.execute(
            text("""
            SELECT s.body,
                   EXISTS(SELECT 1 FROM jobs j WHERE j.case_id=c.id AND j.state='running') AS running,
                   (SELECT a.actor FROM audit a WHERE a.case_id=c.id ORDER BY a.rowid LIMIT 1) AS owner
            FROM cases c JOIN snapshots s ON s.case_id=c.id AND s.version=c.version
            ORDER BY COALESCE(
                (SELECT max(a.rowid) FROM audit a WHERE a.case_id=c.id AND a.action != 'Redacted report exported'),
                (SELECT max(a.rowid) FROM audit a WHERE a.case_id=c.id)
            ) DESC
        """)
        ).mappings()
        allowed = {
            "pending": {"Open", "Pending", "Processing"},
            "flagged": {"Rejected", "Flagged"},
        }
        selected = []
        for row in rows:
            if owner_filter is not None and row["owner"] != owner_filter:
                continue
            item = summary(
                json.loads(cipher.decrypt(row["body"])), bool(row["running"])
            )
            if view == "history" or item["status"] in allowed[view]:
                selected.append(item)
        return selected


def read(cid):
    with engine.connect() as db:
        row = db.execute(
            text(
                "SELECT body FROM snapshots JOIN cases ON cases.id=case_id AND cases.version=snapshots.version WHERE case_id=:c"
            ),
            {"c": cid},
        ).scalar()
    if row is None:
        raise KeyError(cid)
    return json.loads(cipher.decrypt(row))


def events(cid):
    with engine.connect() as db:
        return [
            dict(row)
            for row in db.execute(
                text(
                    "SELECT at,actor,action,version FROM audit WHERE case_id=:c ORDER BY rowid"
                ),
                {"c": cid},
            ).mappings()
        ]


def committed(cid, request_id):
    with engine.connect() as db:
        return db.execute(
            text("SELECT version FROM attempts WHERE case_id=:c AND request_id=:r"),
            dict(c=cid, r=request_id),
        ).scalar()


def save(
    case,
    expected,
    actor,
    actions,
    request_id=None,
    verification_id=None,
    job=None,
    portraits=None,
):
    with engine.begin() as db:
        if job:
            failed = (
                case["screenings"][-1]["assessment"]["verdict"] == "PROCESSING_FAILED"
            )
            advance(case["id"], job, 13, "failed" if failed else "completed", db)
        if (
            verification_id
            and settle_verification(db, case["id"], actor, verification_id, "finished")
            == "cancelled"
        ):
            raise VerificationCancelled()
        updated = db.execute(
            text(
                "UPDATE cases SET version=version+1,status=:s WHERE id=:c AND version=:v"
            ),
            dict(c=case["id"], v=expected, s=case["status"]),
        )
        if updated.rowcount != 1:
            raise Stale()
        case["version"] = expected + 1
        insert_snapshot(db, case)
        if job and portraits:
            payload = cipher.encrypt(json.dumps(portraits, ensure_ascii=False).encode())
            db.execute(
                text("INSERT OR REPLACE INTO portraits VALUES (:c,:j,:p)"),
                dict(c=case["id"], j=job, p=payload),
            )
        for action in actions:
            audit(db, case["id"], case["version"], actor, action)
        if request_id:
            db.execute(
                text("INSERT INTO attempts VALUES (:c,:r,:v)"),
                dict(c=case["id"], r=request_id, v=case["version"]),
            )


def read_portraits(cid, jid):
    with engine.connect() as db:
        payload = db.execute(
            text("SELECT body FROM portraits WHERE case_id=:c AND job_id=:j"),
            dict(c=cid, j=str(jid)),
        ).scalar()
    if payload is None:
        return None
    return json.loads(cipher.decrypt(payload))


def expire():
    days = max(1, int(os.getenv("SCREENING_RETENTION_DAYS", "30")))
    cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(
        timespec="seconds"
    )
    with engine.begin() as db:
        db.exec_driver_sql("DELETE FROM sessions WHERE expires<=unixepoch()")
        for table in (
            "portraits",
            "jobs",
            "attempts",
            "snapshots",
            "audit",
            "verifications",
        ):
            db.execute(
                text(
                    f"DELETE FROM {table} WHERE case_id IN (SELECT id FROM cases WHERE created_at<:t)"
                ),
                {"t": cutoff},
            )
        return db.execute(
            text("DELETE FROM cases WHERE created_at<:t"), {"t": cutoff}
        ).rowcount


def owner(cid):
    with engine.connect() as db:
        return db.execute(
            text("SELECT actor FROM audit WHERE case_id=:c ORDER BY rowid LIMIT 1"),
            {"c": cid},
        ).scalar()


def snapshot(cid, version):
    with engine.connect() as db:
        payload = db.execute(
            text("SELECT body FROM snapshots WHERE case_id=:c AND version=:v"),
            {"c": cid, "v": version},
        ).scalar()
    if payload is None:
        raise KeyError(cid)
    return json.loads(cipher.decrypt(payload))


def session(token, username=None, revoke=False):
    import hashlib, time

    key = hashlib.sha256(token.encode()).hexdigest()
    with engine.begin() as db:
        if username:
            db.execute(
                text("INSERT INTO sessions VALUES (:id,:user,:expires)"),
                dict(id=key, user=username, expires=time.time() + 28800),
            )
        elif revoke:
            db.execute(text("DELETE FROM sessions WHERE id=:id"), {"id": key})
        else:
            return db.execute(
                text("SELECT actor FROM sessions WHERE id=:id AND expires>:now"),
                dict(id=key, now=time.time()),
            ).scalar()


def jobs(cid):
    with engine.connect() as db:
        return [
            dict(r)
            for r in db.execute(
                text("SELECT * FROM jobs WHERE case_id=:c ORDER BY rowid"), {"c": cid}
            ).mappings()
        ]


def start_job(cid, job, user, version, kind, retry):
    with engine.begin() as db:
        row = db.execute(
            text(
                "INSERT OR IGNORE INTO jobs SELECT :c,:id,:u,:v,:k,:retry,:t,'running',1 "
                "FROM cases WHERE id=:c AND version=:v"
            ),
            dict(c=cid, id=job, u=user, v=version, k=kind, retry=retry, t=now()),
        )
        if not row.rowcount:
            raise Stale()
        audit(db, cid, version, user, "Verification started · " + job)


def advance(cid, job, stage, state="running", db=None):
    if db is None:
        with engine.begin() as conn:
            return advance(cid, job, stage, state, conn)
    changed = db.execute(
        text(
            "UPDATE jobs SET state=:s,stage=:stage WHERE id=:id AND case_id=:c AND state='running'"
        ),
        dict(id=job, c=cid, stage=stage, s=state),
    )
    if not changed.rowcount:
        raise VerificationCancelled()
    if state in ("cancelled", "failed", "conflict"):
        row = db.execute(
            text("SELECT actor,version FROM jobs WHERE id=:id"), {"id": job}
        ).one()
        audit(db, cid, row.version, row.actor, "Verification " + state + " · " + job)
