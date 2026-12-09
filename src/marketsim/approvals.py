"""Maker-checker. The agent proposes; a named risk or compliance officer approves.

* KIL - kill switch: the trader's orders are rejected (KILL_SWITCH) from the next session on
* LIM - limit change: tightened limit applies from the next session
* RPT - surveillance report: approval files it to the compliance outbox (`outbox/reports/`)

A proposal is hashed when it is made; an edited proposal cannot be approved.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone

from .audit import AuditLog
from .store import Store

_MACHINE = re.compile(r"(^|[^a-z])(agent|bot|system|service|svc|auto|automation|robot|ai)([^a-z]|$)", re.I)
PREFIX = {"kill_switch": "KIL", "limit_change": "LIM", "report": "RPT"}


class ApprovalError(ValueError):
    pass


def check_checker(checker: str, maker: str) -> None:
    name = (checker or "").strip()
    if not name or name.lower() == maker.lower() or _MACHINE.search(name):
        raise ApprovalError("the checker must be a named officer other than the maker (four-eyes)")
    allowed = {c.strip().lower() for c in os.environ.get("MARKETSIM_CHECKERS", "").split(",") if c.strip()}
    if allowed and name.lower() not in allowed:
        raise ApprovalError(f"{name} is not an authorised risk or compliance officer")


def _hash(p: dict) -> str:
    body = json.dumps({k: p[k] for k in ("kind", "alert_id", "trader", "payload", "note")}, sort_keys=True)
    return hashlib.sha256(body.encode()).hexdigest()


def create(
    store: Store, run_id: str, maker: str, kind: str, alert_id: str, trader: str, payload: dict, note: str
) -> str:
    n = store.db.execute("SELECT COUNT(*) FROM proposals WHERE kind = ?", (kind,)).fetchone()[0] + 1
    pid = f"{PREFIX[kind]}-{n:05d}"
    p = {"kind": kind, "alert_id": alert_id, "trader": trader, "payload": payload, "note": note}
    with store.db:
        store.db.execute(
            "INSERT INTO proposals (id, run_id, kind, alert_id, trader, payload, note, maker, content_hash) "
            "VALUES (?,?,?,?,?,?,?,?,?)",
            (pid, run_id, kind, alert_id, trader, json.dumps(payload), note, maker, _hash(p)),
        )
    return pid


def get(store: Store, pid: str) -> dict | None:
    r = store.db.execute("SELECT * FROM proposals WHERE id = ?", (pid,)).fetchone()
    return dict(r) | {"payload": json.loads(r["payload"])} if r else None


def list_(store: Store, status: str | None = None, run_id: str | None = None) -> list[dict]:
    sql, args = "SELECT id FROM proposals WHERE 1=1", []
    for col, v in (("status", status), ("run_id", run_id)):
        if v:
            sql += f" AND {col} = ?"
            args.append(v)
    return [get(store, r["id"]) for r in store.db.execute(sql + " ORDER BY rowid", args)]


def _decide(store: Store, pid: str, status: str, checker: str) -> None:
    with store.db:
        store.db.execute(
            "UPDATE proposals SET status = ?, checker = ?, decided_at = ? WHERE id = ?",
            (status, checker, datetime.now(timezone.utc).isoformat(timespec="seconds"), pid),
        )


def approve(store: Store, pid: str, checker: str, audit: AuditLog) -> dict:
    p = get(store, pid)
    if p is None:
        raise ApprovalError(f"unknown proposal {pid}")
    if p["status"] != "pending":
        raise ApprovalError(f"{pid} is {p['status']}")
    check_checker(checker, p["maker"])
    if _hash(p) != p["content_hash"]:
        raise ApprovalError(f"{pid} was modified after it was proposed; it cannot be approved")
    result: dict = {"proposal": pid, "kind": p["kind"], "trader": p["trader"]}
    if p["kind"] == "kill_switch":
        store.kill(p["trader"])
        result["effect"] = f"{p['trader']} is switched off; its orders are rejected from the next session"
    elif p["kind"] == "limit_change":
        pl = p["payload"]
        store.set_limit(p["trader"], pl["field"], pl["new"])
        result["effect"] = f"{p['trader']} {pl['field']} {pl['old']} -> {pl['new']}"
    else:
        out = store.path.parent / "outbox" / "reports" / f"{pid}.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            f"# Surveillance report {pid}\n\nAlert {p['alert_id']} · trader {p['trader']} · drafted by "
            f"{p['maker']} · approved by {checker}\n\n{p['payload']['narrative']}\n",
            encoding="utf-8",
        )
        result["effect"] = f"filed to {out.as_posix()}"
    _decide(store, pid, "approved", checker)
    audit.write(
        "approval",
        p["run_id"],
        proposal=pid,
        kind=p["kind"],
        trader=p["trader"],
        checker=checker,
        decision="approved",
        content_hash=p["content_hash"],
    )
    return result


def reject(store: Store, pid: str, checker: str, audit: AuditLog, note: str) -> None:
    p = get(store, pid)
    if p is None or p["status"] != "pending":
        raise ApprovalError(f"{pid} is not pending")
    check_checker(checker, p["maker"])
    if not note.strip():
        raise ApprovalError("a rejection needs a reason")
    _decide(store, pid, "rejected", checker)
    audit.write(
        "approval", p["run_id"], proposal=pid, kind=p["kind"], checker=checker, decision="rejected", note=note
    )
