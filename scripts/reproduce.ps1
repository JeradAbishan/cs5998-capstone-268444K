<#
.SYNOPSIS
  Reproduce every Milestone 3 result of LexAdaptive.

.DESCRIPTION
  Default: recompute all analyses, tables and figures from the committed ranking logs (about 45
  minutes, mostly the router cross-validation) in rag-service/evals/results/. Relevance metrics
  and strategy latencies come from the logs, so they reproduce exactly; only router v2's own
  routing time (tens of milliseconds) is re-timed.

  -Full: additionally start PostgreSQL + pgvector, rebuild both benchmark databases and re-run
  every retrieval (about 2 hours on a 10-core laptop CPU). Latencies then reflect your hardware.

  Run from the repository root:  powershell -ExecutionPolicy Bypass -File scripts\reproduce.ps1 [-Full]
#>
param([switch]$Full)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$service = Join-Path $root "rag-service"
$python = Join-Path $service ".venv\Scripts\python.exe"

function Step($title, [scriptblock]$action) {
    Write-Host "`n== $title" -ForegroundColor Cyan
    & $action
    if ($LASTEXITCODE -and $LASTEXITCODE -ne 0) { throw "Step failed: $title (exit $LASTEXITCODE)" }
}
function Py { & $python @args; if ($LASTEXITCODE -ne 0) { throw "python $args failed" } }

if (-not (Test-Path $python)) {
    Step "Create the Python environment (exact versions)" {
        py -3.12 -m venv (Join-Path $service ".venv")
        & $python -m pip install -r (Join-Path $service "requirements.lock.txt")
    }
}

Push-Location $service
try {
    Step "Rebuild and verify the validation split (train/test must match byte for byte)" {
        Py (Join-Path $root "scripts\rebuild_validation_split.py") (Join-Path $root "data")
    }

    if ($Full) {
        $env:HF_HUB_OFFLINE = ""
        Step "Start PostgreSQL 17 + pgvector" { docker compose -f compose.yaml up -d --wait }
        foreach ($db in "legal_bench", "legal_bench_section") {
            docker exec newfolder-postgres-1 createdb -U legal $db 2>$null
        }
        $main = "postgresql://legal:legal_local@127.0.0.1:5433/legal_bench"
        Step "Index the benchmark corpus (100-word windows)" {
            $env:BENCH_DATABASE_URL = $main; $env:BENCH_VARIANT = ""
            Py -m evals.retrieval_benchmark index
        }
        Step "Log rankings and latencies (validation, test, train, out-of-scope)" {
            foreach ($split in "validation", "test", "train", "challenge") { Py -m evals.retrieval_benchmark run $split }
        }
        Step "Chunking ablation corpus (one passage per section)" {
            $env:BENCH_DATABASE_URL = "postgresql://legal:legal_local@127.0.0.1:5433/legal_bench_section"
            $env:BENCH_VARIANT = "section"
            Py -m evals.retrieval_benchmark index
            foreach ($split in "validation", "test") { Py -m evals.retrieval_benchmark run $split }
        }
        $env:BENCH_VARIANT = ""; $env:BENCH_DATABASE_URL = $main
    } else {
        $env:HF_HUB_OFFLINE = "1"
    }

    Step "Benchmark summaries (best fixed strategy chosen on validation)" {
        foreach ($split in "validation", "train", "test") { Py -m evals.retrieval_benchmark summarize $split }
    }
    Step "Router v2: measured labels, controller comparison, selection on validation" { Py -m evals.routing select all }
    Step "Router v2: frozen configuration scored once on test" { Py -m evals.routing final }
    Step "Router snapshots (v1 and v2 reproduce 1,000 recorded predictions)" {
        Py -m evals.verify_router record
        Py -m evals.verify_router
    }
    Step "Evidence threshold, abstention and escalation" {
        Py -m evals.adaptive tune
        Py -m evals.adaptive final
    }
    Step "Ablations and figures" {
        Py -m evals.ablations
        Py -m evals.figures
    }
    Step "Unit tests" { Py -m unittest discover -s tests/unit }
    Write-Host "`nDone. Results: rag-service\evals\results\  Figures: docs\figures\" -ForegroundColor Green
} finally {
    Pop-Location
}
