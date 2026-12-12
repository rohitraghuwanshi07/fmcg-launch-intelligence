"""Persisted background jobs: DB rows (queued -> running -> done|failed) executed on a thread pool."""
from __future__ import annotations
import datetime as dt, uuid
from concurrent.futures import ThreadPoolExecutor
from sqlalchemy import update
from src import bandit, optimizer, red_team, risk_analytics as ra, scenario_engine as se
from ..core.settings import SETTINGS
from ..db.database import SessionLocal
from ..db.models import Job
from .engine import ENGINE
from .serialize import to_jsonable

_pool = ThreadPoolExecutor(max_workers=SETTINGS.job_workers, thread_name_prefix="job")
_now = lambda: dt.datetime.now(dt.timezone.utc)


def _run(kind: str, inp: se.LaunchInputs, p: dict) -> dict:
    ctx = ENGINE.ctx()
    if kind == "optimize":
        r = optimizer.optimize_strategy(inp, ctx, lam=float(p.get("lam", 0.5)), n_sims=int(p.get("n_sims", 500)), budget_cap=p.get("budget_cap"))
        r["best_inputs"] = r["best_inputs"].to_dict(); r["allocation"] = optimizer.compare_allocations(inp)
        return r
    if kind == "red_team":
        r = red_team.reverse_stress_test(inp, ctx, threshold=float(p.get("threshold", 0.5)))
        r["pre_mortem"] = red_team.pre_mortem(r, inp); return r
    if kind == "sobol":
        return dict(indices=ra.sobol_indices(inp, ctx, n=int(p.get("n", 32))))
    if kind == "pilot":
        pri = bandit.region_priors(inp, ctx); arr = pri["prior_units_per_outlet_week"].to_numpy()
        return dict(priors=pri, policies=bandit.simulate_policies(arr, rounds=int(p.get("rounds", 12))),
                    p_best=dict(zip(pri.region, bandit.posterior_best_probability(arr))))
    raise ValueError(f"Unknown job kind: {kind}")


def _work(jid: str, inputs: dict, kind: str, params: dict):
    with SessionLocal() as db:
        db.execute(update(Job).where(Job.id == jid).values(status="running", started_at=_now())); db.commit()
    try:
        out = to_jsonable(_run(kind, se.LaunchInputs.from_dict(inputs), params)); status, err = "done", None
    except Exception as e:                       # never leak a traceback to clients
        out, status, err = None, "failed", f"{type(e).__name__}: {e}"[:400]
    with SessionLocal() as db:
        db.execute(update(Job).where(Job.id == jid).values(status=status, result=out, error=err, finished_at=_now())); db.commit()


def submit(user_id: int, project_id: int | None, kind: str, inputs: dict, params: dict) -> str:
    jid = uuid.uuid4().hex
    with SessionLocal() as db:
        db.add(Job(id=jid, user_id=user_id, project_id=project_id, kind=kind, params=params or {}, status="queued")); db.commit()
    _pool.submit(_work, jid, inputs, kind, params or {})
    return jid


def fail_orphans() -> int:
    with SessionLocal() as db:
        n = db.execute(update(Job).where(Job.status.in_(["queued", "running"])).values(status="failed", error="Interrupted by a server restart.", finished_at=_now())).rowcount
        db.commit(); return n
