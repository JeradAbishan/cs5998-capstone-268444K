"""Report figures, drawn only from saved results (no retrieval is re-run).

    python -m evals.figures          # -> docs/figures/*.png

Colours follow the Okabe-Ito colour-blind-safe palette in a fixed order, so each strategy keeps
its colour in every figure; text stays in neutral inks and every series is also labelled.
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402

from app.core.config import ROUTER_V2_PATH, SERVICE_ROOT  # noqa: E402
from evals.retrieval_benchmark import RESULTS, ROUTES, load  # noqa: E402

OUT = SERVICE_ROOT.parent / "docs" / "figures"
INK, MUTED, GRID = "#1f2430", "#5a6378", "#e3e6ec"
COLOR = {"BM25": "#0072B2", "Dense": "#E69F00", "Hybrid": "#009E73", "Hierarchical": "#CC79A7",
         "Router v2": "#D55E00", "Router v1": "#56B4E9", "Heuristic": "#7f7f7f", "Oracle": "#000000"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight"})


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    import csv
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", OUT / name)


def target_box(ax, base_ms, base_ndcg, xmax, ymax):
    """Shade the success region: >= 15% faster than the best fixed strategy, <= 0.02 nDCG loss."""
    ax.fill_between([0, 0.85 * base_ms], base_ndcg - 0.02, ymax, color="#009E73", alpha=0.07, lw=0)
    ax.text(0.85 * base_ms - 15, ymax - 0.004, "target region\n(≥15% faster, ≤0.02 loss)", ha="right", va="top",
            fontsize=8, color=MUTED)


def point(ax, x, y, label, color, marker="o", dx=12, dy=0.004, size=60, hollow=False):
    ax.scatter([x], [y], s=size, marker=marker, zorder=4, linewidth=1.5, label=label,
               color="white" if hollow else color, edgecolor=color if hollow else "white")
    ax.annotate(label, (x, y), xytext=(x + dx, y + dy), fontsize=8.5, color=INK)


# Label offsets (ms, nDCG) chosen so labels never overlap marks or each other.
OFFSETS_VAL = {"Dense": (-125, -0.004), "Router v1": (-150, 0.009), "BM25": (25, -0.014), "Hybrid": (15, 0.008),
               "Hierarchical": (-60, -0.02), "Rule-based": (20, -0.004), "Oracle": (15, 0.004)}
OFFSETS_TEST = {"Router v2": (20, 0.006), "Rule-based": (15, 0.006), "Dense": (-20, -0.018)}


def tradeoff_validation():
    routing = RESULTS / "routing"
    config = read_json(routing / "selected.json")["validation"]
    util = read_csv(routing / "utility_validation.csv")
    cls = [r for r in read_csv(routing / "validation_policies.csv") if r["lam"] == "0.0" and r["eps"] == "0.0"]
    rows = load("validation")
    fixed = {s: (np.median([r[f"{s}_ms"] for r in rows]), np.mean([r[f"{s}_ndcg"] for r in rows])) for s in ROUTES}
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    base_ms, base_ndcg = fixed["Hybrid"]
    target_box(ax, base_ms, base_ndcg, 2200, 0.70)
    ax.plot([float(r["median_ms"]) for r in util], [float(r["ndcg"]) for r in util], "-", color=COLOR["Router v2"], lw=2,
            label="Cost-sensitive router (λ sweep)")
    ax.plot([float(r["median_ms"]) for r in cls], [float(r["ndcg"]) for r in cls], "--", color=MUTED, lw=1.5,
            label="Gated classifier (τ sweep)")
    for s, (x, y) in fixed.items():
        point(ax, x, y, s, COLOR[s], marker="s", dx=OFFSETS_VAL[s][0], dy=OFFSETS_VAL[s][1])
    point(ax, config["router_v1"]["median_ms"], config["router_v1"]["ndcg"], "Router v1", COLOR["Router v1"], marker="D",
          dx=OFFSETS_VAL["Router v1"][0], dy=OFFSETS_VAL["Router v1"][1])
    point(ax, config["heuristic"]["median_ms"], config["heuristic"]["ndcg"], "Rule-based", COLOR["Heuristic"], marker="^",
          dx=OFFSETS_VAL["Rule-based"][0], dy=OFFSETS_VAL["Rule-based"][1])
    v2 = config["router_v2"]
    point(ax, float(v2["median_ms"]), float(v2["ndcg"]), f"Router v2 (λ={float(v2['decision_lam']):g}, chosen)",
          COLOR["Router v2"], marker="*", size=200, dx=-500, dy=0.011)
    oracle = (np.median([r[f"{r['oracle']}_ms"] for r in rows]), np.mean([r[f"{r['oracle']}_ndcg"] for r in rows]))
    point(ax, *oracle, "Oracle", COLOR["Oracle"], marker="P")
    ax.set(xlabel="Median retrieval latency (ms)", ylabel="Mean nDCG@10", xlim=(400, 2200), ylim=(0.38, 0.70),
           title="Validation: relevance vs latency of routing policies")
    ax.legend(loc="lower right", fontsize=8.5, handles=ax.get_lines())
    save(fig, "tradeoff_validation.png")


def tradeoff_test():
    rows = {r["system"]: r for r in read_csv(RESULTS / "routing" / "test_policies.csv")}
    names = {"Router v2": "Router v2", "Router v1 (rubric labels)": "Router v1", "Rule-based heuristic": "Heuristic",
             "Oracle (best per query)": "Oracle"}
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    base = rows["Hybrid"]
    target_box(ax, float(base["median_ms"]), float(base["ndcg"]), 2000, 0.76)
    for system, r in rows.items():
        key = names.get(system, system)
        marker = {"Router v2": "*", "Router v1": "D", "Heuristic": "^", "Oracle": "P"}.get(key, "s")
        label = "Rule-based" if key == "Heuristic" else key
        dx, dy = OFFSETS_TEST.get(label, (15, 0.004))
        point(ax, float(r["median_ms"]), float(r["ndcg"]), label, COLOR[key], marker=marker,
              size=200 if key == "Router v2" else 60, dx=dx, dy=dy)
    single = read_json(RESULTS / "ablations" / "summary.json")["test"]["routing_overhead"]
    point(ax, single["router_v2_median_ms"], float(rows["Router v2"]["ndcg"]), "Router v2, single-threaded routing",
          COLOR["Router v2"], marker="*", size=200, hollow=True, dx=-480, dy=0.012)
    ax.set(xlabel="Median retrieval latency (ms)", ylabel="Mean nDCG@10", xlim=(400, 2000), ylim=(0.48, 0.76),
           title="Test (frozen configuration): relevance vs latency")
    save(fig, "tradeoff_test.png")


def reranker_ablation():
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6), sharey=True)
    for ax, split in zip(axes, ("validation", "test")):
        rows = load(split)
        x = np.arange(len(ROUTES))
        with_r = [np.mean([r[f"{s}_ndcg"] for r in rows]) for s in ROUTES]
        without = [np.mean([r[f"{s}_norerank_ndcg"] for r in rows]) for s in ROUTES]
        ax.bar(x - 0.2, without, 0.38, color="#bfc5d2", label="Search order only", edgecolor="white", linewidth=2)
        ax.bar(x + 0.2, with_r, 0.38, color=[COLOR[s] for s in ROUTES], label="With cross-encoder reranking",
               edgecolor="white", linewidth=2)
        for i, (a, b) in enumerate(zip(without, with_r)):
            ax.text(i + 0.2, b + 0.01, f"+{b - a:.2f}", ha="center", fontsize=8, color=INK)
        ax.set_xticks(x, ROUTES)
        ax.set_title(split.capitalize(), fontsize=10)
        ax.grid(axis="x", visible=False)
    from matplotlib.patches import Patch
    axes[0].set_ylabel("Mean nDCG@10")
    fig.legend(handles=[Patch(color="#bfc5d2", label="Search order only (grey)"),
                        Patch(color=MUTED, label="With cross-encoder reranking (strategy colour)")],
               loc="lower center", ncol=2, fontsize=8.5, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Ablation: the cross-encoder reranker", fontsize=11)
    save(fig, "ablation_reranker.png")


def failure_heatmap():
    rows = load("test")
    labels = ROUTES
    matrix = np.array([[np.mean([r[f"{s}_ndcg"] for r in rows if r["label"] == lab]) for s in ROUTES] for lab in labels])
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    im = ax.imshow(matrix, cmap="Blues", vmin=0.3, vmax=0.9)
    for i in range(len(labels)):
        best = int(matrix[i].argmax())
        for j in range(len(ROUTES)):
            mark = " ★" if j == best else (" •" if labels[i] == ROUTES[j] else "")
            ax.text(j, i, f"{matrix[i, j]:.2f}{mark}", ha="center", va="center", fontsize=9,
                    color="white" if matrix[i, j] > 0.68 else INK)
    ax.set_xticks(range(len(ROUTES)), ROUTES)
    ax.set_yticks(range(len(labels)), [f"written for {lab}" for lab in labels])
    ax.grid(False)
    ax.set_title("Test nDCG@10 by rubric label (★ best strategy, • rubric's choice)", fontsize=10)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Mean nDCG@10")
    save(fig, "failure_heatmap_test.png")


def feature_importance():
    import joblib
    from evals.routing import ndcg_matrix, split_data
    router = joblib.load(ROUTER_V2_PATH)
    rows, X = split_data("validation")
    pipe = router.regressor
    features = pipe.named_steps["features"]
    names = features.transformer_list[0][1].named_steps["raw"].get_feature_names_out()
    Z = features.transform(list(X))
    result = permutation_importance(pipe.named_steps["model"], Z, ndcg_matrix(rows), n_repeats=30, random_state=42,
                                    scoring="neg_mean_squared_error")
    order = np.argsort(result.importances_mean)[-10:]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.barh(range(len(order)), result.importances_mean[order], xerr=result.importances_std[order], color=COLOR["Router v2"],
            edgecolor="white", linewidth=2, error_kw=dict(ecolor=MUTED, lw=1))
    ax.set_yticks(range(len(order)), [str(names[i]).replace("_", " ") for i in order])
    ax.set(xlabel="Increase in validation MSE when the feature is shuffled",
           title="Router v2: which query features matter (permutation importance)")
    ax.grid(axis="y", visible=False)
    save(fig, "router_v2_feature_importance.png")


def main():
    tradeoff_validation()
    tradeoff_test()
    reranker_ablation()
    failure_heatmap()
    feature_importance()


if __name__ == "__main__":
    main()
