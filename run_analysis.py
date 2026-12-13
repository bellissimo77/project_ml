# %% setup
from pathlib import Path
import os, json, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import QuantileRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from threadpoolctl import threadpool_limits

from data_source import REVISION, find_data

SEED = 42
REVISION = "d933c7485c86068c8ef2281f4bbb2c43f4dc50"
OUT = Path(os.environ.get("ETH_RESULTS", "results"))
OUT.mkdir(parents=True, exist_ok=True)
CONFIG = {"tree_log": (15, 75, 170), "tree_compact": (7, 125, 100)}
LABEL = {"baseline": "Медиана t−1", "last_block": "Последний блок", "tree_log": "HGB", "tree_compact": "HGB compact", "linear_median": "Линейная медиана"}
SENTINEL = -9999.0

# %% data

def prepare(files):
    cols = ["chain_id", "block_number", "timestamp", "gas_used", "base_fee_per_gas"]
    b = pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)
    b = b.loc[b.block_number.ge(12_965_000)].dropna(subset=["timestamp", "base_fee_per_gas"])
    assert b.chain_id.eq(1).all() and not b.block_number.duplicated().any()
    b = b.sort_values(["timestamp","block_number"]).assign(
        date_utc=lambda d: pd.to_datetime(d.timestamp, unit="s", utc=True),
        base_fee_gwei=lambda d: d.base_fee_per_gas / 1e9)
    b["hour"] = b.date_utc.dt.floor("h")
    b["minute"] = b.date_utc.dt.minute
    group = b.groupby("hour")
    h = group.base_fee_gwei
    full = pd.date_range(b.hour.min(), b.hour.max(), freq="h")
    f = pd.DataFrame(index=full)
    f["median"] = h.median()
    f["close"] = h.last()
    f["open"] = h.first()
    f["tail3"] = h.agg(lambda x: x.tail(3).median())
    f["tail5"] = h.agg(lambda x: x.tail(5).median())
    f["tail15min"] = b.loc[b.minute.ge(45)].groupby("hour").base_fee_gwei.median().reindex(full).fillna(f.tail3)
    f["iqr"] = h.quantile(.75)-h.quantile(.25)
    f["max"], f["min"], f["count"] = h.max(), h.min(), h.size()
    f["minute"], f["first_min"] = group.minute.last(), group.minute.first()
    f["gas"] = group.gas_used.median()/1e6
    for hrs in (2,4,8,24,168):
        f[f"roll{hrs}"] = f["median"].rolling(hrs,min_periods=max(1,hrs//4)).median()
    f["median_lag1"], f["close_lag1"], f["gas_lag1"] = f["median"].shift(1), f.close.shift(1), f.gas.shift(1)
    target = f["median"].rename("actual")
    lag = f.shift(1)
    ix = target.index[target.notna() & lag["median"].notna()]
    lag, y = lag.loc[ix], target.loc[ix]
    z = np.log1p(lag.copy())
    anchor = np.log1p(lag.close)
    for c in lag.columns.difference(["close","gas","gas_lag1","count","minute","first_min"]):
        z[c] -= anchor
    z["close"] = anchor
    z["hour_cos"],z["hour_sin"] = np.cos(2*np.pi*ix.hour/24),np.sin(2*np.pi*ix.hour/24)
    z["weekend"] = (ix.dayofweek >= 5).astype(float)
    assert np.isfinite(lag.close).all()
    assert np.isclose(np.abs(y-lag["median"]).loc["2024"].mean(),2.6557184427002647,atol=1e-8)
    assert (len(y.loc["2024"]),len(y.loc["2025"])) == (7942,3693)
    return z, y, lag, f, len(b)

# %% model selection
def score(y,p):
    e=np.asarray(p)-np.asarray(y)
    return dict(mae=float(np.abs(e).mean()), rmse=float(np.sqrt(np.mean(e**2))),
                p95=float(np.quantile(np.abs(e),.95)), bias=float(e.mean()))

def fit_candidates(X,y):
    # Models estimate a correction in log space. Clip only after mapping back to gwei.
    resid=np.log1p(y)-X.close
    models={}
    for name,(leaves,minleaf,iters) in CONFIG.items():
        models[name]=HistGradientBoostingRegressor(loss="quantile",quantile=.5,max_leaf_nodes=leaves,
                min_samples_leaf=minleaf,max_iter=iters,learning_rate=.05,early_stopping=False,random_state=SEED).fit(X,resid)
    models["linear_median"]=make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
           QuantileRegressor(quantile=.5,alpha=.003,solver="highs")).fit(X,resid)
    return models

def make_predictor(model, columns):
    def predict(x):
        a=pd.DataFrame(np.asarray(x,dtype="float64"),columns=columns)
        a=a.mask(a.eq(SENTINEL))
        return np.maximum(0,np.expm1(a.close.to_numpy()+model.predict(a)))
    return predict

def predictions(X, lag, models):
    p=pd.DataFrame({"baseline":lag["median"],"last_block":lag.close},index=X.index)
    for name,model in models.items():
        p[name]=make_predictor(model,list(X.columns))(X)
    assert np.isfinite(p).all().all()
    return p

def select(X,y,lag):
    # All selection on walk-forward years 2022 and 2023; do not score 2024/25 here.
    blocks=[]; frozen={}
    for period in (2022,2023):
        earlier=X.index.year<period; later=X.index.year==period
        assert X.index[earlier].max()<X.index[later].min()
        p=predictions(X.loc[later],lag.loc[later],fit_candidates(X.loc[earlier],y.loc[earlier]))
        blocks.append(p.sub(y.loc[later],axis=0).abs())
        frozen[str(period)]={k:float(v) for k,v in blocks[-1].mean().items()}
    error=pd.concat(blocks).mean().sort_values()
    # Simple rules are reported alongside trained candidates and must not beat selected model silently.
    trained=[m for m in error.index if m in {*CONFIG,"linear_median"}]
    chosen=trained[0]
    alternative="linear_median" if chosen!="linear_median" else next(m for m in trained if m!="linear_median")
    assert error[chosen]<=error["last_block"] and error[chosen]<=error["baseline"]
    return chosen,alternative,[{"model":m,"mae":float(e),"mae_2022":frozen["2022"][m],"mae_2023":frozen["2023"][m]} for m,e in error.items()]

def daily_ci(y,p):
    e=p.sub(y,axis=0).abs()
    cols=["baseline","chosen"]
    daily=e[cols].resample("D").sum(min_count=1).dropna().to_numpy()
    rng=np.random.default_rng(SEED)
    values=[]
    for _ in range(2500):
        s=daily[rng.integers(len(daily),size=len(daily))].sum(axis=0)
        values.append(100*(1-s[1]/s[0]))
    return np.quantile(values,[.025,.975]).tolist()

def evaluate(X,y,lag,full,chosen,alternative):
    # Freeze parameters after 2023. No retuning or refitting for 2025.
    learn=X.index.year<2024
    models=fit_candidates(X.loc[learn],y.loc[learn])
    p=predictions(X.loc[~learn],lag.loc[~learn],models)
    p=p.rename(columns={chosen:"chosen",alternative:"alternative"})
    results, coverage = {},{}
    for period in ("2024","2025"):
        a=p.loc[period]; b=y.loc[period]
        assert a.index.equals(b.index)
        met={k:score(b,a[k]) for k in ["baseline","last_block","chosen","alternative"]}
        results[period]=dict(n=len(a),**met,improvement_pct=100*(1-met["chosen"]["mae"]/met["baseline"]["mae"]),
                      ci95=daily_ci(b,a))
        coverage[period]=dict(eligible=len(a),total=len(full.loc[period]),first=str(a.index.min()),last=str(a.index.max()))
    return models,p,results,coverage

# %% diagnostics
def diagnose(y,lag,full,p):
    chosen=p.loc["2024", "chosen"]
    p=p.loc[chosen.index]
    y=y.loc[p.index]
    tests=lag.loc[p.index]
    train=lag.loc[lag.index.year<2024]
    cut=float(train["median"].quantile(.9))
    jump_cut=float((train["median"]-full["median"].loc[train.index]).abs().quantile(.95))
    parts=[]
    def add(segment,group,mask):
        b=y.loc[mask]; a=p.loc[mask]
        if len(b):
            parts.append(dict(segment=segment,group=group,n=len(b),baseline=score(b,a.baseline)["mae"],
                    chosen=score(b,a.chosen)["mae"],alternative=score(b,a.alternative)["mae"],p95=score(b,a.chosen)["p95"],
                    bias=score(b,a.chosen)["bias"]))
    for q in range(1,5): add("Квартал","Q"+str(q),p.index.quarter==q)
    for iswk in (False,True): add("Календарь","Выходные" if iswk else "Будни",(p.index.dayofweek>=5)==iswk)
    for sparse in (True,False): add("Плотность t−1","< 6 блоков" if sparse else "≥ 6 блоков",(tests["count"]<6)==sparse)
    for high in (False,True): add("Комиссия t−1","Верхний дециль train" if high else "Ниже P90 train",(tests["median"]>=cut)==high)
    for shock in (False,True): add("Скачок (после факта)","Скачок" if shock else "Обычные часы",(abs(y-tests["median"])>jump_cut)==shock)
    drift=[]
    for name,d in [("train < 2024",full[full.index.year<2024]),("2024",full.loc["2024"]),("2025",full.loc["2025"])]:
        m=d.dropna(subset=["median"])
        drift.append(dict(period=name,n=len(m),median_fee=float(m["median"].median()),median_blocks=float(m["count"].median()),
            p90_fee=float(m["median"].quantile(.9)),median_gas_mln=float(m["gas"].median()),coverage_pct=100*len(m)/len(d)))
    return parts,drift,dict(high_fee_cut=cut,jump_cut=jump_cut)

def explain(X,y,p,models,chosen,alternative):
    import shap
    from lime.lime_tabular import LimeTabularExplainer
    class ExactBackground(shap.maskers.Independent):
        # Near-equal floats can fall on opposite sides of a tree split.
        # A mask skips evaluation only when a value is exactly unchanged.
        def invariants(self, x):
            return np.equal(x, self.data)
    columns=list(X.columns)
    train=X[X.index.year<2024]
    test=X.loc["2024"]
    test_clean=test.dropna()
    # Predefined diagnostics: typical absolute error, largest underestimate, largest overestimate.
    err=(p.loc[test_clean.index,"chosen"]-y.loc[test_clean.index])
    typical=(err.abs()-err.abs().median()).abs().idxmin()
    cases_ix=[typical,err.idxmin(),err.idxmax()]
    names=["Типичный час","Недооценка пика","Переоценка"]
    test_sample=test_clean.sample(n=192,random_state=SEED).sort_index()
    background=train.dropna().sample(n=64,random_state=SEED)
    lime_train=train.dropna().sample(n=min(5000,len(train.dropna())),random_state=SEED)
    combined=pd.concat([test_sample,test_clean.loc[cases_ix]])
    tops={}; shap_details={}; local={}
    for label,model_id in [("chosen",chosen),("alternative",alternative)]:
        print("SHAP and LIME",label,flush=True)
        predictor=make_predictor(models[model_id],columns)
        exp=shap.PermutationExplainer(predictor,ExactBackground(background),feature_names=columns,seed=SEED)
        sv=exp(combined,max_evals=8*(2*len(columns)+1),batch_size=1024,silent=True)
        np.testing.assert_allclose(sv.base_values+sv.values.sum(axis=1),predictor(combined),rtol=1e-8,atol=1e-8)
        importances=np.abs(sv.values[:len(test_sample)]).mean(axis=0)
        tops[label]=sorted([dict(feature=f,value=float(v)) for f,v in zip(columns,importances)],
                           key=lambda x:-x["value"])
        shap_details[label]=[(float(sv.base_values[len(test_sample)+j]),sorted(
            [dict(feature=f,value=float(v)) for f,v in zip(columns,sv.values[len(test_sample)+j])],
            key=lambda x:-abs(x["value"]))) for j in range(len(cases_ix))]
        explainer=LimeTabularExplainer(lime_train.to_numpy(),feature_names=columns,mode="regression",
              discretize_continuous=True,discretizer="quartile",random_state=SEED,
              kernel_width=.75*np.sqrt(len(columns)))
        data=[]
        for t in cases_ix:
            e=explainer.explain_instance(test_clean.loc[t].to_numpy(),predictor,num_features=8,num_samples=6000)
            data.append((float(e.score),float(np.ravel(e.local_pred)[0]),[dict(feature=f,weight=float(w)) for f,w in e.as_list()]))
        local[label]=data
    cases=[]
    for j,(t,name) in enumerate(zip(cases_ix,names)):
        r=p.loc[t]
        base,contrib=shap_details["chosen"][j]
        alt_base,alt_contrib=shap_details["alternative"][j]
        lr,lp,lw=local["chosen"][j]
        ar,ap,aw=local["alternative"][j]
        cases.append(dict(label=name,time=t.isoformat(),actual=float(y.loc[t]),pred=float(r.chosen),
            alt=float(r.alternative),base=float(r.baseline),shap_expected=base,shap=contrib,
            shap_alt_expected=alt_base,shap_alt=alt_contrib,lime_r2=lr,lime_pred=lp,lime=lw,
            lime_alt_r2=ar,lime_alt_pred=ap,lime_alt=aw,
            inputs={k:float(v) for k,v in test_clean.loc[t].items()}))
    return tops,cases,dict(shap_sample_n=len(test_sample),eligible_complete_n=len(test_clean),test_n=len(test),
                         background_n=len(background),lime_train_n=len(lime_train),lime_draws=6000)

# %% exhibits
FEATURE_LABEL = {"close":"комиссия последнего блока", "open":"комиссия первого блока",
    "median":"медиана прошлого часа", "tail3":"медиана 3 последних блоков",
    "tail5":"медиана 5 последних блоков","tail15min":"медиана последней четверти часа",
    "gas":"медиана gas used","gas_lag1":"медиана gas used, лаг 2",
    "iqr":"разброс комиссии (IQR)", "minute":"минута последнего блока",
    "first_min":"минута первого блока","max":"максимальная комиссия", "min":"минимальная комиссия",
    "count":"число наблюдаемых блоков","hour_cos":"час (cos)","hour_sin":"час (sin)",
    "weekend":"выходной","median_lag1":"медиана с лагом 2", "close_lag1":"последний блок, лаг 2"}
for _h in (2,4,8,24,168): FEATURE_LABEL[f"roll{_h}"]=f"медиана за {_h} ч"

def draw(results):
    plt.rcParams.update({"font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False,
                        "axes.labelcolor":"#21334a","xtick.color":"#21334a","ytick.color":"#21334a","font.size":11})
    colors=["#9DAEC1","#0C6E79","#D98739"]
    h=results["holdout"]
    fig,ax=plt.subplots(figsize=(8,4))
    x=np.arange(2)
    for i,(p,key) in enumerate(zip(["Медиана t−1","Итоговая","Линейная / альтернатива"],["baseline","chosen","alternative"])):
        b=ax.bar(x+(i-1)*.23,[h[t][key]["mae"] for t in ("2024","2025")],.22,label=p,color=colors[i])
        ax.bar_label(b,fmt="%.3f",padding=3,fontsize=10)
    ax.set_xticks(x,["2024 · основной тест","2025 · следующий период"])
    ax.set_ylabel("MAE, gwei"); ax.set_ylim(0,3.3); ax.legend(frameon=False,loc="upper right"); ax.grid(axis="y",alpha=.22)
    fig.savefig(OUT/"metrics.png",bbox_inches="tight",dpi=150); plt.close(fig)
    s=results["shap_top"]; top=[r["feature"] for r in s["chosen"][:7]][::-1]
    fig,ax=plt.subplots(figsize=(8,4.2))
    x=np.arange(len(top))
    for label,c,off in [("chosen",colors[1],-.18),("alternative",colors[2],.18)]:
        d={item["feature"]:item["value"] for item in s[label]}
        ax.barh(x+off,[d[k] for k in top],.33,color=c,label="Итоговая" if label=="chosen" else "Альтернатива")
    ax.set_yticks(x,[FEATURE_LABEL.get(k,k) for k in top]); ax.set_xlabel("Среднее |SHAP|, gwei"); ax.legend(frameon=False)
    ax.grid(axis="x",alpha=.22)
    fig.savefig(OUT/"shap.png",bbox_inches="tight",dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4))
    c=results["cases"][1]
    b=ax.bar(["Медиана t−1","Итоговая","Альтернатива","Факт"],[c[k] for k in ["base","pred","alt","actual"]],
            color=[*colors,"#173452"]); ax.bar_label(b,fmt="%.1f",padding=4)
    ax.set_ylim(0,max(c["actual"],c["base"],c["pred"],c["alt"])*1.24+1); ax.set_ylabel("Комиссия, gwei")
    ax.set_title(f"Пример недооценки · {c['time'][:16].replace('T',' ')} UTC",loc="left"); ax.grid(axis="y",alpha=.22)
    fig.savefig(OUT/"case.png",bbox_inches="tight",dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4))
    quarters=[r for r in results["groups"] if r["segment"]=="Квартал"]
    x=np.arange(len(quarters))
    for i,k in enumerate(["baseline","chosen","alternative"]):
        b=ax.bar(x+(i-1)*.23,[r[k] for r in quarters],.22,color=colors[i],
             label=["Медиана t−1","Итоговая","Альтернатива"][i])
        ax.bar_label(b,fmt="%.2f",padding=2,fontsize=8)
    ax.set_xticks(x,[r["group"] for r in quarters]); ax.set_ylabel("MAE, gwei")
    ax.set_ylim(0,max(r["baseline"] for r in quarters)*1.20)
    ax.legend(frameon=False); ax.grid(axis="y",alpha=.22)
    fig.savefig(OUT/"errors.png",bbox_inches="tight",dpi=150); plt.close(fig)

# %% run
def main():
    with threadpool_limits(limits=2):
        files=find_data()
        X,y,lag,full,blocks=prepare(files)
        name,alt,valid=select(X,y,lag)
        mods,p,h,coverage=evaluate(X,y,lag,full,name,alt)
        print("Model choice",name,alt,"holdout",h,flush=True)
        groups,drift,thresholds=diagnose(y,lag,full,p)
        top,cases,scope=explain(X,y,p,mods,name,alt)
        ml=dict(chosen=name,alternative=alt,validation=valid,holdout=h,shap_top=top,cases=cases,
                 groups=groups,drift=drift,test_coverage=coverage,thresholds=thresholds,explanation_scope=scope,
                 revision=REVISION,training_rows=int((X.index.year<2024).sum()),post_london_blocks=blocks,
                 feature_labels=FEATURE_LABEL)
        draw(ml)
        p.assign(actual=y.reindex(p.index)).to_csv(OUT/"holdout_predictions.csv",index_label="target_hour_utc")
        for key in ["validation","groups","drift"]:
            pd.DataFrame(ml[key]).to_csv(OUT/(key+".csv"),index=False)
        import io
        (OUT/"summary.json").write_text(json.dumps(ml,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
        return ml
if __name__=="__main__":
    summary=main()
