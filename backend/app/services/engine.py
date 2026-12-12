"""Service layer: the only place that knows about both the web app and the pure-Python engine in src/."""
from __future__ import annotations
import hashlib, json, threading
from functools import lru_cache
import numpy as np
import pandas as pd
from src import (analogs as an, config, conformal, copilot, readiness as rd, real_data, recommendation_engine as rec,
                 reporting, risk_analytics as ra, scenario_engine as se, shap_explain)
from src import forecasting
from .serialize import to_jsonable


def input_hash(inputs: dict) -> str:
    return hashlib.md5(json.dumps(to_jsonable(inputs), sort_keys=True).encode()).hexdigest()


def _summ(r: dict) -> dict:
    h = r["horizons"].set_index("horizon")
    return dict(p_hurdle=r["p_hurdle"], expected_after_launch_costs=r["expected_after_launch_costs"], units_6m=float(h.loc["6 months", "units_mean"]),
                net_revenue_6m=float(h.loc["6 months", "net_revenue_mean"]), unit_margin_pct=r["unit_economics"]["regular"]["margin_pct"])


class Engine:
    def __init__(self):
        self._lock = threading.Lock(); self._ctx = None; self._panel = None; self._lib = None

    def ready(self) -> bool:
        return forecasting.models_trained() and config.PANEL_PATH.exists()

    def ctx(self):
        with self._lock:
            if self._ctx is None: self._ctx = se.load_context()
            return self._ctx

    def panel(self) -> pd.DataFrame:
        with self._lock:
            if self._panel is None: self._panel = pd.read_csv(config.PANEL_PATH, parse_dates=["date"])
            return self._panel

    def _library(self):
        with self._lock:
            if self._lib is None:
                cat = pd.read_csv(config.CATALOG_PATH) if config.CATALOG_PATH.exists() else pd.DataFrame(columns=["product_id"])
                self._lib = an.build_library(self._panel if self._panel is not None else pd.read_csv(config.PANEL_PATH), cat)
            return self._lib

    # ---------------------------------------------------------------- inputs / meta
    def default_inputs(self) -> dict:
        return to_jsonable(se.LaunchInputs().to_dict())

    def parse(self, d: dict) -> se.LaunchInputs:
        try:
            return se.LaunchInputs.from_dict(d or {})
        except TypeError as e:
            raise ValueError(f"Invalid plan: {e}")

    def meta(self) -> dict:
        ctx = self.ctx() if self.ready() else None
        sup = ctx["coldstart"]["support"] if ctx else {}
        cats = sorted(sup.get("categories", [])) or sorted(set(ctx["elasticity"])) if ctx else []
        lo, hi = ctx["ratio_range"] if ctx else (None, None)
        return to_jsonable(dict(ready=bool(ctx), categories=cats, regions=sup.get("regions", []), positionings=config.POSITIONINGS, pack_units=config.PACK_UNITS,
                                channels=config.CHANNELS, defaults=self.default_inputs(), price_index_range=[lo, hi] if lo else None,
                                currency=config.CURRENCY, disclaimer=config.DISCLAIMER, demo=bool(ctx and ctx.get("demo"))))

    # ---------------------------------------------------------------- analysis
    def analyze(self, inp: se.LaunchInputs, n_sims: int = 2000) -> dict:
        ctx = self.ctx(); res = se.run_assessment(inp, ctx, n_sims=n_sims)
        dec = rec.decide(res); res["decision"] = dec
        recs = rec.generate(res, ctx)
        sc = rd.scores(res, ctx); idx = rd.composite(sc); g, verdict = rd.grade(idx)
        readiness = dict(index=idx, grade=g, verdict=verdict, scores=sc)
        profit = ra.simulate_profit(inp, ctx, ra.draw_noise(ctx, max(n_sims, 500)))
        tr = ra.tail_risk(profit, inp.target_profit)
        counts, edges = np.histogram(profit, bins=30)
        res.update(readiness=readiness, tail_risk=tr, recommendations=[r.to_dict() for r in recs],
                   profit_hist=dict(counts=counts, edges=edges, target=inp.target_profit, var=tr["var"], cvar=tr["cvar"]))
        try:
            res["shap"] = shap_explain.explain_launch(inp, ctx) if shap_explain.supported(ctx) else None
            if res["shap"]: res["shap"].pop("by_week", None)
        except Exception:
            res["shap"] = None
        h = res["horizons"].set_index("horizon"); total = float(h.loc["6 months", "units_mean"])
        res["conformal"] = conformal.conformal_interval(total, ctx["coldstart"]["log_ratio"], 0.2)
        res["conformal"]["median_"] = total * res["conformal"]["centre_multiplier"]
        res["price_response"] = dict(source=ctx["elasticity_source"].get(inp.category, "simulated panel"), elasticity=se.elasticity_for(inp, ctx))
        try:
            res["seasonality"] = real_data.seasonal_context(inp.category, inp.launch_date) if real_data.available() else None
        except Exception:
            res["seasonality"] = None
        res["currency"] = config.CURRENCY; res["disclaimer"] = config.DISCLAIMER
        res["_facts"] = copilot.build_facts(res, dec, recs, readiness, {k: tr[k] for k in ("p_loss", "cvar", "var")})
        return to_jsonable(res)

    def facts(self, inp) -> dict:
        return self.analyze(inp, 600)["_facts"]

    def whatif(self, inp: se.LaunchInputs, kw: dict) -> dict:
        ctx = self.ctx()
        try:
            return to_jsonable(dict(base=_summ(se.run_assessment(inp, ctx, 600)), scenario=_summ(se.run_assessment(se.apply_whatif(inp, **kw), ctx, 600)), applied=kw))
        except ValueError as e:
            from fastapi import HTTPException
            raise HTTPException(422, str(e))

    def sensitivity(self, inp) -> dict:
        ctx = self.ctx()
        return to_jsonable(dict(whatifs=se.what_if_table(inp, ctx, n_sims=400), tornado=se.sensitivity_tornado(inp, ctx), price_curve=se.price_curve(inp, ctx)))

    def analogs(self, inp, k: int = 5) -> dict:
        lib = self._library()
        if not lib.get("traj"): return dict(available=False)
        found = an.find_analogs(inp, lib, k); fc = an.analog_forecast(inp, lib, found)
        base_D, _, _ = se.weekly_base_demand(inp, self.ctx()); model_total = float(base_D[:26].sum())
        return to_jsonable(dict(available=True, analogs=found, forecast=fc, ensemble=an.ensemble_check(model_total, fc)))

    def report_pdf(self, inp, kind: str = "executive") -> bytes:
        ctx = self.ctx(); res = se.run_assessment(inp, ctx, 1000); dec = rec.decide(res); res["decision"] = dec
        recs = rec.generate(res, ctx); meta = dict(mode="demo" if ctx.get("demo") else "real")
        if kind == "detailed":
            return reporting.detailed_pdf(res, recs, dec, meta, whatifs=se.what_if_table(inp, ctx, base=res), sensitivity=se.sensitivity_tornado(inp, ctx))
        return reporting.executive_pdf(res, recs, dec, meta)


ENGINE = Engine()
