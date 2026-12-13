"""Integrity checks for the archived results (no model training)."""
from pathlib import Path
import json
import os
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parent
res=Path(os.environ.get("ETH_RESULTS", root/"results"))
j=json.loads((res/"summary.json").read_text())
p=pd.read_csv(res/"holdout_predictions.csv",index_col="target_hour_utc",parse_dates=True)
assert p.index.is_monotonic_increasing and p.index.is_unique
assert np.isfinite(p).all().all()
for year, metrics in j["holdout"].items():
    y=p.loc[year]
    assert len(y)==metrics["n"]
    for k in ("baseline","last_block","chosen","alternative"):
        err=y[k]-y.actual
        for metric, actual in [("mae",err.abs().mean()),("rmse",np.sqrt((err**2).mean())),
                               ("p95",err.abs().quantile(.95)),("bias",err.mean())]:
            np.testing.assert_allclose(actual,metrics[k][metric],atol=1e-8,rtol=1e-8)
assert j["validation"][0]["model"]==j["chosen"]
for group in {g["segment"] for g in j["groups"]}:
    assert sum(g["n"] for g in j["groups"] if g["segment"]==group)==j["holdout"]["2024"]["n"]
for c in j["cases"]:
    row=p.loc[c["time"]]
    for x,k in [("actual","actual"),("pred","chosen"),("alt","alternative"),("base","baseline")]:
        np.testing.assert_allclose(c[x],row[k],atol=1e-8)
    for pred,explain,out in [("pred","shap_expected","shap"),("alt","shap_alt_expected","shap_alt")]:
        np.testing.assert_allclose(c[explain]+sum(r["value"] for r in c[out]),c[pred],atol=1e-8,rtol=1e-8)
print("PASS: metrics/rows, split totals, groups and SHAP additivity for both models.")
