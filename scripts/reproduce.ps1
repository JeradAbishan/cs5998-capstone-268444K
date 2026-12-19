<#
.SYNOPSIS
  Reproduce every Milestone 3 result of LexAdaptive.

.DESCRIPTION
  Default: recompute all analyses, tables and figures from the committed ranking logs (about 45
  minutes, mostly the router cross-validation) in rag-service/evals/results/. The first run downloads
  the two revision-pinned MiniLM models (about 170 MB); router selection embeds the questions. Relevance metrics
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
function Invoke-Python { & $python @args; if ($LASTEXITCODE -ne 0) { throw "python $args failed" } }

if (-not (Test-Path $python)) {
    Step "Create the Python environment (exact versions)" {
        # py.exe, not py: PowerShell names are case-insensitive, so a bare "py" could resolve to a function.
        py.exe -3.12 -m venv (Join-Path $service ".venv")
        if ($LASTEXITCODE -ne 0) { throw "Could not create the virtual environment (is Python 3.12 installed?)" }
        Invoke-Python -m pip install -r (Join-Path $service "requirements.lock.txt")
    }
}

Push-Location $service
try {
    Step "Rebuild and verify the validation split (train/test must match byte for byte)" {
        Invoke-Python (Join-Path $root "scripts\rebuild_validation_split.py") (Join-Path $root "data")
    }

    if ($Full) {
        Step "Start PostgreSQL 17 + pgvector" { docker compose -f compose.yaml up -d --wait }
        foreach ($db in "legal_bench", "legal_bench_section") {
            docker exec newfolder-postgres-1 createdb -U legal $db 2>$null
        }
        $main = "postgresql://legal:legal_local@127.0.0.1:5433/legal_bench"
        Step "Index the benchmark corpus (100-word windows)" {
            $env:BENCH_DATABASE_URL = $main; $env:BENCH_VARIANT = ""
            Invoke-Python -m evals.retrieval_benchmark index
        }
        Step "Log rankings and latencies (validation, test, train, out-of-scope)" {
            foreach ($split in "validation", "test", "train", "challenge") { Invoke-Python -m evals.retrieval_benchmark run $split }
        }
        Step "Chunking ablation corpus (one passage per section)" {
            $env:BENCH_DATABASE_URL = "postgresql://legal:legal_local@127.0.0.1:5433/legal_bench_section"
            $env:BENCH_VARIANT = "section"
            Invoke-Python -m evals.retrieval_benchmark index
            foreach ($split in "validation", "test") { Invoke-Python -m evals.retrieval_benchmark run $split }
        }
        $env:BENCH_VARIANT = ""; $env:BENCH_DATABASE_URL = $main
    }

    Step "Benchmark summaries (best fixed strategy chosen on validation)" {
        foreach ($split in "validation", "train", "test") { Invoke-Python -m evals.retrieval_benchmark summarize $split }
    }
    Step "Router v2: measured labels, controller comparison, selection on validation" { Invoke-Python -m evals.routing select all }
    Step "Router v2: frozen configuration scored once on test" { Invoke-Python -m evals.routing final }
    Step "Router snapshots (v1 and v2 reproduce 1,000 recorded predictions)" {
        Invoke-Python -m evals.verify_router record
        Invoke-Python -m evals.verify_router
    }
    Step "Evidence threshold, abstention and escalation" {
        Invoke-Python -m evals.adaptive tune
        Invoke-Python -m evals.adaptive final
    }
    Step "Ablations and figures" {
        Invoke-Python -m evals.ablations
        Invoke-Python -m evals.figures
    }
    Step "Unit tests" { Invoke-Python -m unittest discover -s tests/unit }
    Write-Host "`nDone. Results: rag-service\evals\results\  Figures: docs\figures\" -ForegroundColor Green
} finally {
    Pop-Location
}
