"""Local SQLite store. Every write operation uses a serialized, atomic transaction."""

import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import create_engine, event
from sqlalchemy.pool import NullPool

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("FARM_DATA", ROOT / "data")).resolve()
DATA.mkdir(parents=True, exist_ok=True)
ART = DATA / "artifacts"
ART.mkdir(exist_ok=True)
DB = DATA / "farm_database.db"
engine = create_engine("sqlite:///" + str(DB), poolclass=NullPool)


@event.listens_for(engine, "connect")
def configure(db, _):
    db.row_factory = sqlite3.Row
    db.execute("pragma foreign_keys=ON")
    db.execute("pragma busy_timeout=30000")


def now():
    return datetime.now(timezone.utc).isoformat()


def uid():
    return uuid.uuid4().hex


def dump(x):
    return json.dumps(x, allow_nan=False)


def rows(c, sql, args=()):
    return [dict(r) for r in c.execute(sql, args)]


@contextmanager
def tx(write=False):
    c = engine.raw_connection()
    try:
        c.execute("begin immediate" if write else "begin")
        yield c
        c.commit()
    except BaseException:
        c.rollback()
        raise
    finally:
        c.close()


def backup(dest):
    with sqlite3.connect(DB) as src, sqlite3.connect(dest) as dst:
        src.backup(dst)


def init():
    with tx(True) as c:
        n = c.execute("pragma user_version").fetchone()[0]
        if n > 2:
            raise RuntimeError("Database requires newer software")
        if n == 0:
            for stmt in (ROOT / "database/schema.sql").read_text().split(";"):
                if stmt.strip():
                    c.execute(stmt)
            c.execute("pragma user_version=1")
        if n < 2:
            if n == 1:
                # Separate read connection snapshots the committed schema before migration.
                backup(DATA / ("pre-v2-" + uid() + ".db"))
            c.execute("alter table samples add column sensor_id text")
            c.execute("pragma user_version=2")


def log(c, module, message, severity="INFO"):
    c.execute(
        "insert into application_logs(timestamp,severity,module,message) values(?,?,?,?)",
        (now(), severity, module, message),
    )
