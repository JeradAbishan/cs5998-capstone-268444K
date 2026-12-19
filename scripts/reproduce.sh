#!/usr/bin/env bash
# Reproduce every Milestone 3 result of LexAdaptive (Linux/macOS twin of scripts/reproduce.ps1).
#
# Default: recompute all analyses, tables and figures from the committed ranking logs in
# rag-service/evals/results/ (about 45 minutes, mostly the router cross-validation). Relevance
# metrics and strategy latencies come from the logs, so they reproduce exactly; only router v2's
# own routing time (tens of milliseconds) is re-timed. The first run downloads the two
# revision-pinned MiniLM models (about 170 MB); router selection embeds the questions.
#
# --full: additionally start PostgreSQL + pgvector, rebuild both benchmark databases and re-run
# every retrieval (about 2 hours on a 10-core laptop CPU). Latencies then reflect your hardware.
#
# Run from anywhere:  bash scripts/reproduce.sh [--full]
set -euo pipefail

FULL=0
[[ "${1:-}" == "--full" ]] && FULL=1
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SERVICE="$ROOT/rag-service"
PYTHON="$SERVICE/.venv/bin/python"

step() { printf '\n\033[36m== %s\033[0m\n' "$1"; }

if [[ ! -x "$PYTHON" ]]; then
    step "Create the Python environment (exact versions)"
    python3.12 -m venv "$SERVICE/.venv"
    "$PYTHON" -m pip install -r "$SERVICE/requirements.lock.txt"
fi

cd "$SERVICE"

step "Rebuild and verify the validation split (train/test must match byte for byte)"
"$PYTHON" "$ROOT/scripts/rebuild_validation_split.py" "$ROOT/data"

if [[ $FULL -eq 1 ]]; then
    step "Start PostgreSQL 17 + pgvector"
    docker compose -f compose.yaml up -d --wait
    for db in legal_bench legal_bench_section; do
        docker exec newfolder-postgres-1 createdb -U legal "$db" 2>/dev/null || true
    done
    MAIN="postgresql://legal:legal_local@127.0.0.1:5433/legal_bench"

    step "Index the benchmark corpus (100-word windows)"
    BENCH_DATABASE_URL="$MAIN" BENCH_VARIANT="" "$PYTHON" -m evals.retrieval_benchmark index

    step "Log rankings and latencies (validation, test, train, out-of-scope)"
    for split in validation test train challenge; do
        BENCH_DATABASE_URL="$MAIN" BENCH_VARIANT="" "$PYTHON" -m evals.retrieval_benchmark run "$split"
    done

    step "Chunking ablation corpus (one passage per section)"
    SECTION="postgresql://legal:legal_local@127.0.0.1:5433/legal_bench_section"
    BENCH_DATABASE_URL="$SECTION" BENCH_VARIANT=section "$PYTHON" -m evals.retrieval_benchmark index
    for split in validation test; do
        BENCH_DATABASE_URL="$SECTION" BENCH_VARIANT=section "$PYTHON" -m evals.retrieval_benchmark run "$split"
    done
    export BENCH_DATABASE_URL="$MAIN"
fi
export BENCH_VARIANT=""

step "Benchmark summaries (best fixed strategy chosen on validation)"
for split in validation train test; do "$PYTHON" -m evals.retrieval_benchmark summarize "$split"; done

step "Router v2: measured labels, controller comparison, selection on validation"
"$PYTHON" -m evals.routing select all

step "Router v2: frozen configuration scored once on test"
"$PYTHON" -m evals.routing final

step "Router snapshots (v1 and v2 reproduce 1,000 recorded predictions)"
"$PYTHON" -m evals.verify_router record
"$PYTHON" -m evals.verify_router

step "Evidence threshold, abstention and escalation"
"$PYTHON" -m evals.adaptive tune
"$PYTHON" -m evals.adaptive final

step "Ablations and figures"
"$PYTHON" -m evals.ablations
"$PYTHON" -m evals.figures

step "Unit tests"
"$PYTHON" -m unittest discover -s tests/unit

printf '\n\033[32mDone. Results: rag-service/evals/results/  Figures: docs/figures/\033[0m\n'
