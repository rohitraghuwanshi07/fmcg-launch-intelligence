"""Portfolio analytics over the retail panel (revenue, units, category/region mix, monthly trend, top products)."""
from __future__ import annotations
import pandas as pd
from .serialize import to_jsonable


def overview(panel: pd.DataFrame) -> dict:
    d = panel.assign(revenue=panel["units"] * panel["price"], month=panel["date"].dt.to_period("M").dt.to_timestamp())
    monthly = d.groupby("month").agg(revenue=("revenue", "sum"), units=("units", "sum")).reset_index()
    cats = d.groupby("category").agg(revenue=("revenue", "sum"), units=("units", "sum")).reset_index().sort_values("revenue", ascending=False)
    regions = d.groupby("region").agg(revenue=("revenue", "sum")).reset_index().sort_values("revenue", ascending=False)
    top = d.groupby(["product_id", "category"]).agg(revenue=("revenue", "sum"), units=("units", "sum")).reset_index().nlargest(10, "revenue")
    promo = float(d.loc[d.promo_flag == 1, "units"].mean() / max(d.loc[d.promo_flag == 0, "units"].mean(), 1e-9)) if "promo_flag" in d else None
    return to_jsonable(dict(kpis=dict(revenue=float(d.revenue.sum()), units=float(d.units.sum()), products=int(d.product_id.nunique()),
                                      stores=int(d.store_id.nunique()), promo_lift=promo, start=d.date.min(), end=d.date.max()),
                            monthly=monthly, categories=cats, regions=regions, top_products=top))
