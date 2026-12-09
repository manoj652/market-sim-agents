"""`marketsim` command line: simulate a session, run the surveillance agent, approve controls, evaluate, and replay
order files through the matching engine."""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from . import __version__, approvals
from .agent import RunReport, run
from .audit import AuditLog, verify
from .backends import ClaudeBackend, ModelBackend, OfflineBackend
from .engine import random_commands, replay
from .sim import simulate
from .store import Store
from .surveillance import scan

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Order-matching engine, multi-agent market simulation, and an AI surveillance agent with officer approval.",
)
console = Console()
HOME = typer.Option(
    Path(os.environ.get("MARKETSIM_HOME", ".marketsim")), "--home", help="market.db, audit.jsonl"
)
OFFLINE = typer.Option(False, "--offline", help="Use the deterministic offline analyst instead of Claude.")


def _backend(offline: bool) -> ModelBackend:
    return OfflineBackend() if offline else ClaudeBackend()


def _open(home: Path) -> tuple[Store, AuditLog]:
    return Store(home / "market.db"), AuditLog(home / "audit.jsonl")


def _money(ticks: int) -> str:
    sign = "-" if ticks < 0 else ""
    return f"{sign}${abs(ticks) / 100:,.2f}"


def _session_table(stats: dict, positions: dict, pnl: dict) -> Table:
    t = Table(header_style="bold")
    for col in ("trader", "orders", "cancels", "rejects", "fills", "position", "P&L"):
        t.add_column(col, justify="left" if col == "trader" else "right")
    for k, s in stats.items():
        t.add_row(
            k,
            str(s["orders"]),
            str(s["cancels"]),
            str(s["rejects"]),
            str(s["fills"]),
            str(positions[k]),
            _money(pnl[k]),
        )
    return t


def _report(rep: RunReport) -> None:
    s = rep.session
    console.print(
        f"\n[bold]{rep.run_id}[/]  seed {rep.seed} · {s['trades']} trades · volume {s['volume']} · "
        f"close {_money(s['close'])} · {s['rejects']} risk rejects · {len(rep.alerts)} alert(s) · model "
        f"{rep.model} · turns {rep.turns} · cost ${rep.cost_usd:.4f}"
    )
    if rep.killed_at_start:
        console.print(f"switched off for this session: {', '.join(rep.killed_at_start)}")
    t = Table(header_style="bold")
    for col in ("alert", "type", "trader", "score", "action", "detail"):
        t.add_column(col)
    for a in rep.actions:
        x = next(al for al in rep.alerts if al["id"] == a["alert_id"])
        t.add_row(
            a["alert_id"],
            x["type"],
            a["trader"],
            f"{x['score']:.2f}",
            a["action"] + (" (harness)" if a.get("by") == "harness" else ""),
            a.get("proposal", ""),
        )
    console.print(t)
    if rep.violations:
        console.print(f"[yellow]{len(rep.violations)} action(s) refused by policy[/]")
    pend = [p for p in rep.proposals if p["status"] == "pending"]
    if pend:
        console.print(
            f"[bold]{len(pend)} proposal(s) await an officer:[/] " + ", ".join(p["id"] for p in pend)
        )
        console.print("  approve with [bold]marketsim approve <id> --approver <name>[/]")
    if rep.final_text:
        console.print(f"\n[dim]{rep.final_text}[/]")


@app.callback()
def main(version: bool = typer.Option(False, "--version", is_eager=True)) -> None:
    if version:
        console.print(__version__)
        raise typer.Exit()


@app.command("simulate")
def simulate_cmd(
    seed: int = typer.Option(1, help="Random seed: same seed, same session."),
    steps: int = typer.Option(300),
    home: Path = HOME,
    alerts: bool = typer.Option(True, help="Also run the surveillance detectors."),
) -> None:
    """Run one trading session under the current controls and print each trader's activity."""
    store, _ = _open(home)
    killed, overrides = store.controls()
    r = simulate(seed, steps, overrides=overrides, killed=killed)
    sm = r.summary()
    console.print(
        f"seed {seed} · {steps} steps · {sm['trades']} trades · volume {sm['volume']} · O/H/L/C "
        f"{_money(sm['open'])}/{_money(sm['high'])}/{_money(sm['low'])}/{_money(sm['close'])} · "
        f"tape {sm['tape_digest']}"
    )
    if killed:
        console.print(f"switched off: {', '.join(sorted(killed))}")
    console.print(_session_table(r.stats, r.positions, r.pnl))
    if alerts:
        for a in scan(r):
            console.print(f"  [bold]{a.type}[/] {a.trader} score {a.score} ({a.severity})")


@app.command("run")
def run_cmd(
    seed: int = typer.Option(1),
    steps: int = typer.Option(300),
    home: Path = HOME,
    offline: bool = OFFLINE,
    json_out: Path | None = typer.Option(None, "--json", help="Write the run report as JSON."),
) -> None:
    """Simulate a session, scan it, and let the agent work the alerts."""
    store, audit = _open(home)
    rep = run(store, _backend(offline), audit, seed=seed, steps=steps)
    _report(rep)
    if json_out:
        json_out.write_text(json.dumps(rep.to_dict(), indent=2, default=str), encoding="utf-8")


@app.command()
def demo(
    claude: bool = typer.Option(False, "--claude", help="Use Claude instead of the offline analyst."),
    home: Path = typer.Option(Path(".marketsim-demo"), "--home"),
) -> None:
    """Fresh demo: one session with planted spoofing, a runaway algo and a fat finger."""
    if home.exists():
        shutil.rmtree(home)
    store, audit = _open(home)
    rep = run(store, _backend(not claude), audit, seed=1)
    _report(rep)
    console.print(
        f"\nNext: [bold]marketsim approve {rep.proposals[0]['id'] if rep.proposals else 'KIL-00001'} "
        f'--approver "Dana Okafor" --home {home}[/], then [bold]marketsim simulate --home {home}[/]'
    )


@app.command("watch")
def watch(
    every: float = typer.Option(60.0, help="Seconds between sessions."),
    sessions: int = typer.Option(0, help="Stop after this many sessions (0 = run until interrupted)."),
    first_seed: int = typer.Option(1),
    home: Path = HOME,
    offline: bool = OFFLINE,
) -> None:
    """Automation: run a session and the agent on a schedule, each under the controls approved so far."""
    store, audit = _open(home)
    n = 0
    while True:
        rep = run(store, _backend(offline), audit, seed=first_seed + n)
        _report(rep)
        n += 1
        if sessions and n >= sessions:
            break
        time.sleep(every)


@app.command("alerts")
def alerts_cmd(home: Path = HOME, run_id: str | None = typer.Option(None, "--run")) -> None:
    """List surveillance alerts and what happened to them."""
    store, _ = _open(home)
    t = Table(header_style="bold")
    for col in ("alert", "run", "type", "trader", "score", "status", "actions"):
        t.add_column(col)
    for a in store.alerts(run_id):
        t.add_row(
            a["id"],
            a["run_id"],
            a["type"],
            a["trader"],
            f"{a['score']:.2f}",
            a["status"],
            ", ".join(a["outcome"].get("actions", [])),
        )
    console.print(t)


@app.command("proposals")
def proposals_cmd(home: Path = HOME, status: str | None = typer.Option(None)) -> None:
    """List kill-switch, limit and report proposals."""
    store, _ = _open(home)
    t = Table(header_style="bold")
    for col in ("id", "kind", "trader", "alert", "status", "checker", "detail"):
        t.add_column(col)
    for p in approvals.list_(store, status=status):
        pl = p["payload"]
        detail = ", ".join(pl.get("reasons", [])) or (
            f"{pl['field']} {pl['old']} -> {pl['new']}" if "field" in pl else pl.get("narrative", "")[:60]
        )
        t.add_row(p["id"], p["kind"], p["trader"], p["alert_id"], p["status"], p["checker"] or "", detail)
    console.print(t)


@app.command()
def approve(
    proposal_id: str,
    approver: str = typer.Option(..., "--approver", help="Named risk or compliance officer."),
    home: Path = HOME,
) -> None:
    """Approve a proposal (four-eyes)."""
    store, audit = _open(home)
    try:
        res = approvals.approve(store, proposal_id, approver, audit)
    except approvals.ApprovalError as e:
        console.print(f"[red]{e}[/]")
        raise typer.Exit(1) from e
    console.print(f"[green]approved[/] {proposal_id}: {res['effect']}")


@app.command()
def reject(
    proposal_id: str,
    approver: str = typer.Option(..., "--approver"),
    note: str = typer.Option(..., "--note"),
    home: Path = HOME,
) -> None:
    """Reject a proposal with a reason."""
    store, audit = _open(home)
    try:
        approvals.reject(store, proposal_id, approver, audit, note)
    except approvals.ApprovalError as e:
        console.print(f"[red]{e}[/]")
        raise typer.Exit(1) from e
    console.print(f"rejected {proposal_id}")


@app.command()
def controls(home: Path = HOME) -> None:
    """Kill switches and limit overrides the next session runs with."""
    store, _ = _open(home)
    killed, overrides = store.controls()
    console.print(f"switched off: {', '.join(sorted(killed)) or 'none'}")
    for t, o in sorted(overrides.items()):
        console.print(f"{t}: {o}")


@app.command("audit-verify")
def audit_verify(home: Path = HOME) -> None:
    """Check the hash chain of the audit log."""
    problems = verify(home / "audit.jsonl")
    if problems:
        for p in problems:
            console.print(f"[red]{p}[/]")
        raise typer.Exit(1)
    console.print("[green]audit chain intact[/]")


@app.command("eval")
def eval_cmd(
    out: Path = typer.Option(Path("reports/eval"), "--out"),
    live: bool = typer.Option(False, "--live", help="Also score Claude (needs ANTHROPIC_API_KEY)."),
) -> None:
    """Score the agent on three seeded sessions; exit 1 if any gate fails."""
    from .evals import markdown, run_eval, save

    results = [run_eval(OfflineBackend, out / "work-offline")]
    if live:
        results.append(run_eval(ClaudeBackend, out / "work-claude"))
    save(results, out)
    console.print(markdown(results))
    if not all(r.passed for r in results):
        raise typer.Exit(1)


@app.command("replay")
def replay_cmd(
    commands: Path = typer.Argument(
        ..., help="Order file: N,id,trader,B|S,L|M|I,price,qty or C,id per line."
    ),
    out: Path | None = typer.Option(None, "--out", help="Write events here instead of stdout."),
) -> None:
    """Replay an order file through the matching engine (same output format as the Java engine)."""
    lines = replay(commands.read_text(encoding="utf-8").splitlines())
    text = "\n".join(lines) + "\n"
    if out:
        out.write_text(text, encoding="utf-8", newline="\n")
    else:
        sys.stdout.write(text)


@app.command("gen-orders")
def gen_orders(
    n: int = typer.Option(20_000, "--n"),
    seed: int = typer.Option(7),
    out: Path = typer.Option(Path("orders.csv"), "--out"),
) -> None:
    """Write a reproducible random order file for engine parity tests."""
    out.write_text("\n".join(random_commands(n, seed)) + "\n", encoding="utf-8", newline="\n")
    console.print(f"wrote {n} commands to {out}")


if __name__ == "__main__":  # pragma: no cover
    app()
