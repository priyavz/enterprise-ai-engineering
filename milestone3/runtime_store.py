"""Opt-in, local-only SQLite cache and completed-turn snapshots.

No pickle, network service, API key, or model prompt is stored here.
Snapshots do include conversation/report contents for this synthetic demo.
"""
from __future__ import annotations
import hashlib
import json
import os
import re
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

SCHEMA = 1
CACHE_LIMITS = {'vector': 1000, 'retrieval': 256, 'review': 512}
CACHE_TTL = {'vector': 90*86400, 'retrieval': 7*86400, 'review': 7*86400}


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def source_revision(paths) -> str:
    return digest([(p.name, hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths])


def validate_session(session: str) -> str:
    if not isinstance(session, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,80}', session):
        raise ValueError('Session ID must be 1–80 letters, digits, hyphens or underscores.')
    return session


class RuntimeStore:
    def __init__(self, directory: Path):
        directory=Path(directory)
        if directory.is_symlink():
            raise ValueError('Runtime directory must not be a symlink.')
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError('Invalid runtime directory.')
        if os.name == 'posix':
            if directory.stat().st_uid != os.getuid() or directory.stat().st_mode & 0o077:
                raise PermissionError('Runtime directory must be owned by you and private (chmod 700).')
        self.path=directory/'runtime.sqlite3'
        # Open with restrictive permissions before SQLite sees the file.
        fd=os.open(self.path, os.O_CREAT|os.O_RDWR|getattr(os,'O_NOFOLLOW',0),0o600)
        try:
            st=os.fstat(fd)
            if os.name=='posix' and (st.st_uid!=os.getuid() or st.st_mode & 0o077 or st.st_nlink!=1):
                raise PermissionError('Runtime database must be private and owned by you.')
        finally:
            os.close(fd)
        with self.connect() as db:
            version=db.execute('PRAGMA user_version').fetchone()[0]
            if version not in {0, SCHEMA}:
                raise RuntimeError('Unsupported runtime database version; preserve it and use a new runtime directory.')
            db.executescript("""
                CREATE TABLE IF NOT EXISTS cache(
                    kind TEXT NOT NULL, key TEXT NOT NULL, value TEXT NOT NULL,
                    written REAL NOT NULL, PRIMARY KEY(kind,key));
                CREATE INDEX IF NOT EXISTS cache_age ON cache(kind,written);
                CREATE TABLE IF NOT EXISTS sessions(
                    namespace TEXT NOT NULL, session TEXT NOT NULL,
                    revision INTEGER NOT NULL, state TEXT NOT NULL,
                    PRIMARY KEY(namespace,session));
                CREATE TABLE IF NOT EXISTS turn_metrics(
                    trace_id TEXT PRIMARY KEY, namespace TEXT NOT NULL,
                    session TEXT NOT NULL, created REAL NOT NULL, metrics TEXT NOT NULL);
            """)
            db.execute(f'PRAGMA user_version={SCHEMA}')

    @contextmanager
    def connect(self):
        db=sqlite3.connect(self.path,timeout=5)
        try:
            with db:
                yield db
        finally:
            db.close()

    def get(self, kind, key):
        if kind not in CACHE_LIMITS: raise ValueError('Unknown cache kind.')
        with self.connect() as db:
            row=db.execute('SELECT value,written FROM cache WHERE kind=? AND key=?',(kind,key)).fetchone()
        if row is None or time.time()-row[1]>CACHE_TTL[kind]:
            return None
        try:
            return json.loads(row[0])
        except (TypeError,ValueError):
            return None

    def put(self, kind, key, value):
        if kind not in CACHE_LIMITS: raise ValueError('Unknown cache kind.')
        data=json.dumps(value,ensure_ascii=False,allow_nan=False)
        now=time.time()
        with self.connect() as db:
            db.execute('INSERT OR REPLACE INTO cache VALUES (?,?,?,?)',(kind,key,data,now))
            db.execute('DELETE FROM cache WHERE kind=? AND written<?',(kind,now-CACHE_TTL[kind]))
            db.execute('''DELETE FROM cache WHERE kind=? AND key IN (
                SELECT key FROM cache WHERE kind=? ORDER BY written DESC,key LIMIT -1 OFFSET ?)''',
                (kind,kind,CACHE_LIMITS[kind]))

    def load_session(self, namespace, session):
        validate_session(session)
        with self.connect() as db:
            row=db.execute('SELECT revision,state FROM sessions WHERE namespace=? AND session=?',(namespace,session)).fetchone()
        if row is None: return 0, {}
        value=json.loads(row[1])
        if not isinstance(value,dict) or (value and not isinstance(value.get('messages'),list)):
            raise RuntimeError('Invalid stored session. Use a new session ID.')
        return row[0],value

    def save_turn(self, namespace, session, expected, state, metrics):
        validate_session(session)
        serialized=json.dumps(state,ensure_ascii=False,allow_nan=False)
        with self.connect() as db:
            # Atomic, completed turn only; reject concurrent writes to the same session.
            db.execute('BEGIN IMMEDIATE')
            row=db.execute('SELECT revision FROM sessions WHERE namespace=? AND session=?',(namespace,session)).fetchone()
            if (row[0] if row else 0)!=expected:
                raise RuntimeError('Session changed in another process. Retry to load its latest completed turn.')
            db.execute('INSERT OR REPLACE INTO sessions VALUES (?,?,?,?)',(namespace,session,expected+1,serialized))
            db.execute('INSERT INTO turn_metrics VALUES (?,?,?,?,?)',
                       (metrics['trace_id'],namespace,session,time.time(),json.dumps(metrics,allow_nan=False)))

    def metrics(self, namespace, session):
        validate_session(session)
        with self.connect() as db:
            rows=db.execute('SELECT metrics FROM turn_metrics WHERE namespace=? AND session=? ORDER BY created',(namespace,session)).fetchall()
        return [json.loads(r[0]) for r in rows]

    def clear_session(self, namespace, session):
        validate_session(session)
        with self.connect() as db:
            # Keep an empty revision tombstone to reject concurrent stale writers.
            db.execute('BEGIN IMMEDIATE')
            row=db.execute('SELECT revision FROM sessions WHERE namespace=? AND session=?',(namespace,session)).fetchone()
            if row:
                db.execute('UPDATE sessions SET revision=?,state=? WHERE namespace=? AND session=?',(row[0]+1,'{}',namespace,session))
            else:
                db.execute('INSERT INTO sessions VALUES (?,?,?,?)',(namespace,session,1,'{}'))
            db.execute('DELETE FROM turn_metrics WHERE namespace=? AND session=?',(namespace,session))
