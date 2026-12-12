"""Measured routing labels, controller comparison and confidence-gated routing (router v2).

The project definition promised routing labels derived from measured strategy performance,
replacing the provisional writing-rubric labels used by router v1. Built from the benchmark
ranking logs (``evals/results/<split>/rankings.jsonl``):

1. Labels. For each training question, utility u(s) = nDCG@10(s) - lambda * latency(s) / P95,
   with P95 the 95th-percentile strategy latency on train. Among strategies within epsilon of
   the best utility, the fastest becomes the label (near-ties prefer speed).
2. Controllers. A rule-based router, Logistic Regression, Random Forest and XGBoost on TF-IDF,
   pre-retrieval query-performance (QPP) and sentence-embedding features, compared by
   out-of-fold utility regret over five topic-grouped folds of the training split.
3. Gating. The controller's route is taken only when its probability reaches tau; otherwise
   the strongest fixed strategy (chosen on validation) runs.

lambda, epsilon and tau are chosen on validation against the project's success criterion
(>= 15% lower median latency with <= 0.02 nDCG@10 loss vs the best fixed strategy). The test
split is scored once, with the frozen configuration.

    python -m evals.routing select             # both families: train CV, validation choices -> results/routing/
    python -m evals.routing select utility     # rerun one family, then re-apply the selection rule
    python -m evals.routing select choose      # only re-apply the selection rule to saved results
    python -m evals.routing final              # frozen configuration on test; saves router v2

A cost-sensitive alternative is compared under the same rule: multi-output regressors predict
each strategy's nDCG@10 and the router picks the best expected nDCG minus lambda * latency.
"""
import csv
import json
import sys
import time
from collections import Counter
from statistics import mean, median

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from app.core.config import SERVICE_ROOT
from app.rag.ingestion.chunking import passages, terms
from app.rag.retrieval.controller import Controller, GatedRouter, UtilityRouter
from app.rag.retrieval.features import CASE, SECTION, STATUTE, QueryEmbedding, QueryFeatures
from evals.retrieval_benchmark import RESULTS, ROUTES, SEED, best_fixed, cluster_bootstrap, load, queries, records

OUT = RESULTS / "routing"
MODEL_V2 = SERVICE_ROOT / "model" / "legal_retrieval_router_v2.joblib"
LAMBDAS = (0.0, 0.05, 0.1, 0.2)
EPSILONS = (0.0, 0.01, 0.02, 0.05)
TAUS = tuple(round(float(t), 2) for t in np.arange(0.25, 1.0001, 0.05))  # 0.25: always follow (4 classes)
MAX_LOSS, MIN_REDUCTION = 0.02, 0.15
NEAR_TIE = 0.01  # latency reductions within one percentage point count as equally fast

# (family, features, hyperparameters). Order breaks ties in favour of simpler models.
CANDIDATES = [
    ("LR", "tfidf", dict(C=4.0)),        # router v1's features, retrained on measured labels
    ("LR", "tfidf+qpp", dict(C=1.0)),
    ("LR", "tfidf+qpp", dict(C=4.0)),
    ("LR", "emb+qpp", dict(C=1.0)),
    ("RF", "qpp", dict(min_samples_leaf=3)),
    ("RF", "emb+qpp", dict(min_samples_leaf=3)),
    ("XGB", "qpp", dict(max_depth=3)),
    ("XGB", "emb+qpp", dict(max_depth=3)),
]
# Cost-sensitive alternative: multi-output regressors of per-strategy nDCG@10.
REGRESSORS = [
    ("Ridge", "tfidf+qpp", dict(alpha=3.0)),
    ("Ridge", "emb+qpp", dict(alpha=3.0)),
    ("Ridge", "emb+qpp", dict(alpha=30.0)),
    ("RF", "qpp", dict(min_samples_leaf=10)),
    ("RF", "emb+qpp", dict(min_samples_leaf=10)),
    ("XGB", "qpp", dict(max_depth=2)),
    ("XGB", "emb+qpp", dict(max_depth=2)),
]
DECISION_LAMBDAS = tuple(round(float(x), 3) for x in np.linspace(0.0, 1.5, 31))


# ---------------------------------------------------------------- data and labels
def corpus_statistics():
    """Passage document frequencies of the benchmark corpus, tokenised exactly as BM25 indexes it."""
    df, n = Counter(), 0
    for _, r in records():
        title = r["instruction"][:300] or "Untitled"
        for body in passages(r["output"] or r["instruction"]):
            df.update(set(terms(f"{title} Answer {body}")))
            n += 1
    return dict(df), n


def split_data(split):
    rows = load(split)
    text = {q["query_id"]: q["question"] for q in queries(split)}
    return rows, np.array([text[r["query_id"]] for r in rows], dtype=object)


def latency_scale(rows):
    return float(np.percentile([r[f"{s}_ms"] for r in rows for s in ROUTES], 95))


def utilities(row, lam, scale):
    return {s: row[f"{s}_ndcg"] - lam * row[f"{s}_ms"] / scale for s in ROUTES}


def measured_label(row, lam, eps, scale):
    u = utilities(row, lam, scale)
    top = max(u.values())
    return min((s for s in ROUTES if u[s] >= top - eps - 1e-12), key=lambda s: row[f"{s}_ms"])


def regret(rows, routes, lam, scale):
    return mean(max(utilities(r, lam, scale).values()) - utilities(r, lam, scale)[s] for r, s in zip(rows, routes))


# ---------------------------------------------------------------- controllers
def heuristic_route(question):
    """Rule-based router built from the writing rubric's surface cues; no training data."""
    low = question.lower()
    if SECTION.search(question) or STATUTE.search(question) or CASE.search(question):
        return "BM25"
    if low.startswith(("where", "which part", "in the rules", "in which", "which stage", "which step")) or \
            any(cue in low for cue in (" stages", " steps ", " procedure", " parts of", " provisions")):
        return "Hierarchical"
    return "Dense" if len(terms(question)) >= 18 else "Hybrid"


def build(spec, stats):
    family, kind, params = spec
    if family == "LR":
        model = LogisticRegression(max_iter=4000, class_weight="balanced", random_state=SEED, **params)
    elif family == "RF":
        model = RandomForestClassifier(n_estimators=400, class_weight="balanced", n_jobs=-1, random_state=SEED, **params)
    else:
        model = XGBClassifier(n_estimators=300, learning_rate=0.05, subsample=0.9, colsample_bytree=0.8,
                              n_jobs=-1, random_state=SEED, **params)
    return Controller(Pipeline([("features", channels(kind, stats)), ("model", model)]),
                      balanced_sample_weight=family == "XGB")


def channels(kind, stats):
    word = ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, strip_accents="unicode"))
    char = ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True,
                                    strip_accents="unicode"))
    qpp = ("qpp", Pipeline([("raw", QueryFeatures(*stats)), ("scale", StandardScaler())]))
    return FeatureUnion({"tfidf": [word, char], "tfidf+qpp": [word, char, qpp], "qpp": [qpp],
                         "emb+qpp": [("emb", QueryEmbedding()), qpp]}[kind])


def build_regressor(spec, stats):
    family, kind, params = spec
    if family == "Ridge":
        model = Ridge(random_state=SEED, **params)
    elif family == "RF":
        model = RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=SEED, **params)
    else:
        model = XGBRegressor(n_estimators=300, learning_rate=0.05, subsample=0.9, colsample_bytree=0.8,
                             n_jobs=-1, random_state=SEED, **params)
    return Pipeline([("features", channels(kind, stats)), ("model", model)])


def ndcg_matrix(rows):
    return np.array([[r[f"{s}_ndcg"] for s in ROUTES] for r in rows])


def typical_latency(rows):
    return {s: float(median(r[f"{s}_ms"] for r in rows)) for s in ROUTES}


def cross_validate_regressor(spec, X, rows, topics, scale, stats):
    """Out-of-fold expected nDCG; scored by mean utility regret of the decision over DECISION_LAMBDAS."""
    Y = ndcg_matrix(rows)
    oof = np.zeros_like(Y)
    for fit, held in GroupKFold(n_splits=5).split(X, Y, groups=topics):
        oof[held] = build_regressor(spec, stats).fit(list(X[fit]), Y[fit]).predict(list(X[held]))
    router = UtilityRouter(None, typical_latency(rows), scale, 0.0)
    regrets = [regret(rows, router.decide(np.clip(oof, 0, 1), lam), lam, scale) for lam in DECISION_LAMBDAS]
    return dict(cv_regret=float(mean(regrets)), cv_rmse=float(np.sqrt(np.mean((np.clip(oof, 0, 1) - Y) ** 2))))


def name(spec):
    family, kind, params = spec
    return f"{family} · {kind} · " + ", ".join(f"{k}={v}" for k, v in params.items())


def cross_validate(spec, X, y, topics, rows, lam, scale, stats):
    oof = np.zeros((len(X), len(ROUTES)))
    for fit, held in GroupKFold(n_splits=5).split(X, y, groups=topics):
        oof[held] = build(spec, stats).fit(X[fit], y[fit]).predict_proba(X[held])
    chosen = [ROUTES[i] for i in oof.argmax(axis=1)]
    return dict(cv_regret=regret(rows, chosen, lam, scale), cv_accuracy=accuracy_score(y, chosen),
                cv_macro_f1=f1_score(y, chosen, labels=list(ROUTES), average="macro", zero_division=0))


def routing_ms(model, X):
    """Per-question routing time (feature extraction + prediction), one question at a time."""
    infer = model.predict_proba if hasattr(model, "predict_proba") else model.predict
    infer(list(X[:1]))
    out = []
    for q in X:
        t = time.perf_counter(); infer([q]); out.append(1000 * (time.perf_counter() - t))
    return out


# ---------------------------------------------------------------- policies
def policy(rows, routes, overhead):
    """Mean nDCG@10 and latency percentiles when query i runs routes[i] after overhead[i] ms of routing."""
    ms = sorted(r[f"{s}_ms"] + o for r, s, o in zip(rows, routes, overhead))
    return dict(ndcg=round(mean(r[f"{s}_ndcg"] for r, s in zip(rows, routes)), 4),
                median_ms=round(median(ms), 1), p95_ms=round(ms[int(np.ceil(0.95 * len(ms))) - 1], 1),
                oracle_regret=round(mean(r[f"{r['oracle']}_ndcg"] - r[f"{s}_ndcg"] for r, s in zip(rows, routes)), 4))


def gated_routes(probabilities, tau, fallback):
    return [ROUTES[int(p.argmax())] if p.max() >= tau else fallback for p in probabilities]


def overheads(rows, routes, route_ms, uses_embedding):
    """Routing cost; BM25 never needs the query embedding unless the router itself used it."""
    return [m + (r["embed_ms"] if uses_embedding and s == "BM25" else 0) for r, s, m in zip(rows, routes, route_ms)]


def against(baseline, result):
    return dict(ndcg_loss=round(baseline["ndcg"] - result["ndcg"], 4),
                latency_reduction=round(1 - result["median_ms"] / baseline["median_ms"], 4))


def calibration(probabilities, labels, bins=10):
    """Expected calibration error of the top-class probability, and the multiclass Brier score."""
    top = probabilities.max(axis=1)
    correct = np.array([ROUTES[int(p.argmax())] == y for p, y in zip(probabilities, labels)], dtype=float)
    edges = np.linspace(0.25, 1.0, bins + 1)
    ece = sum(abs(top[m].mean() - correct[m].mean()) * m.mean()
              for lo, hi in zip(edges[:-1], edges[1:]) if (m := (top >= lo) & (top < hi + 1e-9)).any())
    onehot = np.array([[y == r for r in ROUTES] for y in labels], dtype=float)
    return dict(ece=round(float(ece), 4), brier=round(float(np.mean(np.sum((probabilities - onehot) ** 2, axis=1))), 4),
                bins=[dict(lo=round(float(lo), 3), hi=round(float(hi), 3), n=int(m.sum()),
                           confidence=round(float(top[m].mean()), 3), accuracy=round(float(correct[m].mean()), 3))
                      for lo, hi in zip(edges[:-1], edges[1:]) if (m := (top >= lo) & (top < hi + 1e-9)).any()])


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


# ---------------------------------------------------------------- commands
def context():
    stats = corpus_statistics()
    train, X_train = split_data("train")
    val, X_val = split_data("validation")
    QueryEmbedding().transform(np.concatenate([X_train, X_val]))  # embed once; reused by every fit
    fallback = best_fixed()
    return dict(stats=stats, train=train, X_train=X_train, val=val, X_val=X_val,
                topics=np.array([r["topic"] for r in train]), scale=latency_scale(train), fallback=fallback,
                fixed_val=policy(val, [fallback] * len(val), [0] * len(val)))


def select_classifiers(c):
    """Plan-faithful approach: measured labels over the (lambda, epsilon) grid, four controller families, gating."""
    train, val, X_train, X_val, scale, stats = (c[k] for k in ("train", "val", "X_train", "X_val", "scale", "stats"))
    label_grid, cv_rows, val_rows = [], [], []
    for lam in LAMBDAS:
        for eps in EPSILONS:
            y = np.array([measured_label(r, lam, eps, scale) for r in train])
            y_val = [measured_label(r, lam, eps, scale) for r in val]
            label_grid.append(dict(lam=lam, eps=eps, **{f"train_{s}": int(sum(y == s)) for s in ROUTES},
                                   **{f"val_{s}": y_val.count(s) for s in ROUTES},
                                   rubric_agreement_train=round(mean(r["label"] == l for r, l in zip(train, y)), 3)))
            scores = []
            for spec in CANDIDATES:
                cv = cross_validate(spec, X_train, y, c["topics"], train, lam, scale, stats)
                scores.append((cv["cv_regret"], CANDIDATES.index(spec), spec))
                cv_rows.append(dict(lam=lam, eps=eps, model=name(spec), **{k: round(v, 4) for k, v in cv.items()}))
            heur = [heuristic_route(q) for q in X_train]
            cv_rows.append(dict(lam=lam, eps=eps, model="Rule-based heuristic",
                                cv_regret=round(regret(train, heur, lam, scale), 4),
                                cv_accuracy=round(accuracy_score(y, heur), 4),
                                cv_macro_f1=round(f1_score(y, heur, labels=list(ROUTES), average="macro", zero_division=0), 4)))
            spec = min(scores, key=lambda t: t[:2])[2]
            model = build(spec, stats).fit(X_train, y)
            proba = model.predict_proba(X_val)
            route_ms = routing_ms(model, X_val)
            print(f"lambda={lam} eps={eps}: labels {dict(Counter(y))}; CV-selected {name(spec)}", flush=True)
            for tau in TAUS:
                routes = gated_routes(proba, tau, c["fallback"])
                result = policy(val, routes, overheads(val, routes, route_ms, spec[1].startswith("emb")))
                val_rows.append(dict(lam=lam, eps=eps, model=name(spec), tau=tau,
                                     routed_away=round(mean(r != c["fallback"] for r in routes), 3),
                                     **result, **against(c["fixed_val"], result)))
    write_csv(OUT / "label_grid.csv", label_grid)
    write_csv(OUT / "cv_models.csv", cv_rows)
    write_csv(OUT / "validation_policies.csv", val_rows)


def single_threaded(pipeline):
    """Use one thread at inference: identical predictions, but no thread start-up cost per question
    (Random Forest routing fell from ~188 ms to ~35 ms per question)."""
    model = pipeline.steps[-1][1]
    if "n_jobs" in model.get_params():
        model.set_params(n_jobs=1)
    return pipeline


def fit_utility_router(spec, rows, X, scale, stats, lam=0.0):
    return UtilityRouter(build_regressor(spec, stats).fit(list(X), ndcg_matrix(rows)), typical_latency(rows), scale, lam)


def select_utility(c):
    """Cost-sensitive approach: regress each strategy's nDCG@10, decide by expected utility, sweep lambda."""
    train, val, X_train, X_val, scale, stats = (c[k] for k in ("train", "val", "X_train", "X_val", "scale", "stats"))
    cv_rows, scores = [], []
    for spec in REGRESSORS:
        cv = cross_validate_regressor(spec, X_train, train, c["topics"], scale, stats)
        scores.append((cv["cv_regret"], REGRESSORS.index(spec), spec))
        cv_rows.append(dict(model=name(spec), **{k: round(v, 4) for k, v in cv.items()}))
        print(f"{name(spec)}: {cv}", flush=True)
    spec = min(scores, key=lambda t: t[:2])[2]
    router = fit_utility_router(spec, train, X_train, scale, stats)
    expected = router.expected_ndcg(X_val)
    route_ms = routing_ms(router.regressor, X_val)
    val_rows = []
    for lam in DECISION_LAMBDAS:
        routes = router.decide(expected, lam)
        result = policy(val, routes, overheads(val, routes, route_ms, spec[1].startswith("emb")))
        val_rows.append(dict(model=name(spec), decision_lam=lam, **{f"share_{s}": round(routes.count(s) / len(routes), 2) for s in ROUTES},
                             **result, **against(c["fixed_val"], result)))
    write_csv(OUT / "utility_cv.csv", cv_rows)
    write_csv(OUT / "utility_validation.csv", val_rows)


def read_csv(path):
    with path.open(encoding="utf-8") as f:
        return [{k: (float(v) if k not in ("model",) else v) for k, v in r.items()} for r in csv.DictReader(f)]


def choose(c):
    """Apply one selection rule across both families: max latency reduction with nDCG@10 loss <= MAX_LOSS."""
    rows = [dict(r, family="classifier") for r in read_csv(OUT / "validation_policies.csv")]
    rows += [dict(r, family="utility") for r in read_csv(OUT / "utility_validation.csv")]
    feasible = [r for r in rows if r["ndcg_loss"] <= MAX_LOSS]
    if feasible:
        # Near-tie tolerance: settings within one percentage point of the largest latency saving
        # are practically equally fast, so the most relevant of them is preferred.
        fastest = max(r["latency_reduction"] for r in feasible)
        chosen = max((r for r in feasible if r["latency_reduction"] >= fastest - NEAR_TIE),
                     key=lambda r: (r["ndcg"], r["latency_reduction"]))
    else:
        chosen = min(rows, key=lambda r: (r["ndcg_loss"], -r["latency_reduction"]))
    val, X_val = c["val"], c["X_val"]
    specs = {name(s): ("classifier", s) for s in CANDIDATES} | {name(s): ("utility", s) for s in REGRESSORS}
    family, spec = specs[chosen["model"]]
    if family == "classifier":
        y = np.array([measured_label(r, chosen["lam"], chosen["eps"], c["scale"]) for r in c["train"]])
        proba = build(spec, c["stats"]).fit(c["X_train"], y).predict_proba(X_val)
        diagnostics = dict(calibration=calibration(proba, [measured_label(r, chosen["lam"], chosen["eps"], c["scale"]) for r in val]))
        decision = dict(lam=chosen["lam"], eps=chosen["eps"], tau=chosen["tau"])
    else:
        router = fit_utility_router(spec, c["train"], c["X_train"], c["scale"], c["stats"])
        err = router.expected_ndcg(X_val) - ndcg_matrix(val)
        diagnostics = dict(validation_rmse_by_strategy={s: round(float(np.sqrt(np.mean(err[:, i] ** 2))), 4)
                                                        for i, s in enumerate(ROUTES)})
        decision = dict(decision_lam=chosen["decision_lam"])
    v1 = policy(val, [r["routed"] for r in val], [r["route_ms"] for r in val])
    heur = policy(val, [heuristic_route(q) for q in X_val], [0.0] * len(val))
    config = dict(
        family=family, model=dict(family=spec[0], features=spec[1], params=spec[2]), **decision,
        fallback=c["fallback"], latency_scale_ms=round(c["scale"], 1),
        meets_target_on_validation=bool(chosen["ndcg_loss"] <= MAX_LOSS and chosen["latency_reduction"] >= MIN_REDUCTION),
        validation=dict(router_v2=chosen, best_fixed=dict(system=c["fallback"], **c["fixed_val"]),
                        router_v1=dict(**v1, **against(c["fixed_val"], v1)),
                        heuristic=dict(**heur, **against(c["fixed_val"], heur)), **diagnostics),
        selection_rule=f"among settings with nDCG@10 loss <= {MAX_LOSS} vs the best fixed strategy on validation (both "
                       f"families), those within {NEAR_TIE:.0%} of the largest median-latency reduction count as equally fast "
                       "and the most relevant is chosen; models are chosen by 5-fold topic-grouped CV utility regret on train")
    (OUT / "selected.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(json.dumps(config, indent=2))


def select(which="all"):
    OUT.mkdir(parents=True, exist_ok=True)
    c = context()
    if which in ("all", "classifier"):
        select_classifiers(c)
    if which in ("all", "utility"):
        select_utility(c)
    choose(c)


def final():
    config = json.loads((OUT / "selected.json").read_text(encoding="utf-8"))
    stats = corpus_statistics()
    train, X_train = split_data("train")
    test, X_test = split_data("test")
    spec = (config["model"]["family"], config["model"]["features"], config["model"]["params"])
    fallback, scale = config["fallback"], config["latency_scale_ms"]
    QueryEmbedding().transform(np.concatenate([X_train, X_test]))
    uses_embedding = spec[1].startswith("emb")
    if config["family"] == "classifier":
        y = np.array([measured_label(r, config["lam"], config["eps"], scale) for r in train])
        controller = build(spec, stats).fit(X_train, y)
        proba = controller.predict_proba(X_test)
        route_ms = routing_ms(controller, X_test)
        routes = gated_routes(proba, config["tau"], fallback)
        deployed = GatedRouter(controller, config["tau"], fallback, metadata=config["model"])
        extra = dict(test_label_calibration=calibration(proba, [measured_label(r, config["lam"], config["eps"], scale) for r in test]))
    else:
        deployed = fit_utility_router(spec, train, X_train, scale, stats, lam=config["decision_lam"])
        deployed.metadata = config["model"] | dict(decision_lam=config["decision_lam"])
        single_threaded(deployed.regressor)
        expected = deployed.expected_ndcg(X_test)
        route_ms = routing_ms(deployed.regressor, X_test)
        routes = deployed.decide(expected)
        err = expected - ndcg_matrix(test)
        extra = dict(test_rmse_by_strategy={s: round(float(np.sqrt(np.mean(err[:, i] ** 2))), 4) for i, s in enumerate(ROUTES)})

    systems = {s: policy(test, [s] * len(test), [0] * len(test)) for s in ROUTES}
    systems["Rule-based heuristic"] = policy(test, [heuristic_route(q) for q in X_test], [0.0] * len(test))
    systems["Router v1 (rubric labels)"] = policy(test, [r["routed"] for r in test], [r["route_ms"] for r in test])
    systems["Router v2"] = policy(test, routes, overheads(test, routes, route_ms, uses_embedding))
    systems["Oracle (best per query)"] = policy(test, [r["oracle"] for r in test], [0] * len(test))
    base = systems[fallback]
    table = [dict(system=k, **v, **against(base, v)) for k, v in systems.items()]
    v2 = systems["Router v2"]
    summary = dict(
        split="test", queries=len(test), frozen_config={k: v for k, v in config.items() if k != "validation"},
        best_fixed_on_validation=fallback, router_v2=v2 | against(base, v2),
        router_v2_ndcg_delta_ci95_scenario_bootstrap=cluster_bootstrap(
            [r | dict(route=s) for r, s in zip(test, routes)], lambda r: r[f"{r['route']}_ndcg"] - r[f"{fallback}_ndcg"]),
        route_counts=dict(Counter(routes)),
        meets_target=bool(base["ndcg"] - v2["ndcg"] <= MAX_LOSS and 1 - v2["median_ms"] / base["median_ms"] >= MIN_REDUCTION),
        **extra)
    write_csv(OUT / "test_policies.csv", table)
    (OUT / "test_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    joblib.dump(deployed, MODEL_V2)
    for t in table:
        print(f"{t['system']:30}{t['ndcg']:8.3f}{t['median_ms']:9.0f}{t['p95_ms']:9.0f}{t['ndcg_loss']:9.3f}{t['latency_reduction']:9.1%}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "select":
        select(sys.argv[2] if len(sys.argv) > 2 else "all")
    elif len(sys.argv) == 2 and sys.argv[1] == "final":
        final()
    else:
        sys.exit("Usage: python -m evals.routing select [all|classifier|utility|choose] | final")
