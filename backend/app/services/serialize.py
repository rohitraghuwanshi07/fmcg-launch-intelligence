from __future__ import annotations
import dataclasses, datetime as dt, math
from pathlib import Path
import numpy as np
import pandas as pd

def to_jsonable(x):
    """Recursively convert numpy / pandas / dataclass / datetime values to plain JSON types (NaN, inf -> None)."""
    if x is None or isinstance(x, (str, bool)): return x
    if isinstance(x, (int,)) and not isinstance(x, bool): return x
    if isinstance(x, (float, np.floating)):
        f = float(x); return f if math.isfinite(f) else None
    if isinstance(x, np.integer): return int(x)
    if isinstance(x, np.bool_): return bool(x)
    if isinstance(x, (pd.Timestamp, dt.datetime, dt.date)): return x.isoformat()
    if isinstance(x, pd.DataFrame): return [to_jsonable(r) for r in x.to_dict("records")]
    if isinstance(x, pd.Series): return to_jsonable(x.to_dict())
    if isinstance(x, np.ndarray): return [to_jsonable(v) for v in x.tolist()]
    if dataclasses.is_dataclass(x) and not isinstance(x, type): return to_jsonable(dataclasses.asdict(x))
    if isinstance(x, dict): return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)): return [to_jsonable(v) for v in x]
    if isinstance(x, Path): return str(x)
    if pd.isna(x) if np.isscalar(x) else False: return None
    return str(x)
