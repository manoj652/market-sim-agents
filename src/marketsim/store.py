"""SQLite state: surveillance alerts, proposals awaiting a checker, and the risk controls (kill switches and limit
overrides) that the next session runs with. Session tapes are kept as JSON next to the database."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from .sim import SimResult
from .surveillance import Alert

SCHEMA = """
CREATE TABLE IF NOT EXISTS alerts (
  id TEXT PRIMARY KEY, run_id TEXT, type TEXT, trader TEXT, score REAL, severity TEXT,
  evidence TEXT, status TEXT DEFAULT 'open', outcome TEXT DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS proposals (
  id TEXT PRIMARY KEY, run_id TEXT, kind TEXT, alert_id TEXT, trader TEXT, payload TEXT, note TEXT,
  maker TEXT, content_hash TEXT, status TEXT DEFAULT 'pending', checker TEXT, decided_at TEXT
);
CREATE TABLE IF NOT EXISTS controls (
  trader TEXT PRIMARY KEY, killed INTEGER DEFAULT 0, overrides TEXT DEFAULT '{}'
);
"""


class Store:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    # ------------------------------------------------------------------ sessions
    def save_session(self, run_id: str, r: SimResult) -> Path:
        p = self.path.parent / "sessions" / f"{run_id}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(r.to_dict()), encoding="utf-8")
        return p

    def load_session(self, run_id: str) -> SimResult:
        p = self.path.parent / "sessions" / f"{run_id}.json"
        return SimResult.from_dict(json.loads(p.read_text(encoding="utf-8")))

    # ------------------------------------------------------------------ alerts
    def add_alerts(self, run_id: str, alerts: list[Alert]) -> list[str]:
        ids = []
        with self.db:
            n = self.db.execute("SELECT COUNT(*) FROM alerts").fetchone()[0]
            for a in alerts:
                n += 1
                aid = f"ALT-{n:05d}"
                self.db.execute(
                    "INSERT INTO alerts (id, run_id, type, trader, score, severity, evidence) VALUES (?,?,?,?,?,?,?)",
                    (aid, run_id, a.type, a.trader, a.score, a.severity, json.dumps(a.evidence)),
                )
                ids.append(aid)
        return ids

    def alert(self, aid: str) -> dict | None:
        r = self.db.execute("SELECT * FROM alerts WHERE id = ?", (aid,)).fetchone()
        if r is None:
            return None
        return dict(r) | {"evidence": json.loads(r["evidence"]), "outcome": json.loads(r["outcome"])}

    def alerts(self, run_id: str | None = None, status: str | None = None) -> list[dict]:
        sql, args = "SELECT id FROM alerts WHERE 1=1", []
        for col, v in (("run_id", run_id), ("status", status)):
            if v:
                sql += f" AND {col} = ?"
                args.append(v)
        return [self.alert(r["id"]) for r in self.db.execute(sql + " ORDER BY id", args)]

    def set_alert(self, aid: str, status: str, outcome: dict) -> None:
        with self.db:
            self.db.execute(
                "UPDATE alerts SET status = ?, outcome = ? WHERE id = ?", (status, json.dumps(outcome), aid)
            )

    # ------------------------------------------------------------------ controls
    def controls(self) -> tuple[set[str], dict[str, dict]]:
        killed, overrides = set(), {}
        for r in self.db.execute("SELECT * FROM controls"):
            if r["killed"]:
                killed.add(r["trader"])
            o = json.loads(r["overrides"])
            if o:
                overrides[r["trader"]] = o
        return killed, overrides

    def _control(self, trader: str) -> None:
        self.db.execute("INSERT OR IGNORE INTO controls (trader) VALUES (?)", (trader,))

    def kill(self, trader: str, on: bool = True) -> None:
        with self.db:
            self._control(trader)
            self.db.execute("UPDATE controls SET killed = ? WHERE trader = ?", (int(on), trader))

    def set_limit(self, trader: str, field: str, value: int) -> None:
        with self.db:
            self._control(trader)
            r = self.db.execute("SELECT overrides FROM controls WHERE trader = ?", (trader,)).fetchone()
            o = json.loads(r["overrides"]) | {field: value}
            self.db.execute("UPDATE controls SET overrides = ? WHERE trader = ?", (json.dumps(o), trader))
