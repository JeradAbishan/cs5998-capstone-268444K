<#
Start LexAdaptive for a live demo: the database, the API and the web app, with the models warmed up.

    powershell -ExecutionPolicy Bypass -File scripts\demo.ps1

Run it from the repository root after the one-time setup in the README ("Run the application locally").
The API and the web app open in their own windows; close those windows to stop them. The web app is
built once and served as a production bundle, so pages load quickly while you record. The script ends
by asking one out-of-scope question, which loads the embedding model and the reranker without calling
the LLM; without this warm-up the first real question can take up to a minute.
#>
param([int]$ApiPort = 8000, [int]$WebPort = 5173)
$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
$service = Join-Path $root "rag-service"
$web = Join-Path $root "frontend"
$python = Join-Path $service ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) { throw "Missing $python. Do the one-time setup in the README first." }
if (-not (Test-Path (Join-Path $service ".env"))) { throw "Missing rag-service\.env. Copy .env.example and set GEMINI_API_KEY." }
if (-not (Test-Path (Join-Path $web "node_modules"))) { throw "Missing frontend\node_modules. Run 'npm ci' in frontend first." }
foreach ($port in $ApiPort, $WebPort) {
    if (Get-NetTCPConnection -State Listen -LocalPort $port -ErrorAction SilentlyContinue) {
        throw "Port $port is already in use. Close the program using it, or pass -ApiPort / -WebPort."
    }
}

Write-Host "1/5 Starting the database (Docker Desktop must be running)..."
Push-Location $service
docker compose up -d --wait
$dockerExit = $LASTEXITCODE
Pop-Location
if ($dockerExit -ne 0) { throw "The database did not start. Open Docker Desktop, wait until it is running, then retry." }

Write-Host "2/5 Building the web app..."
Push-Location $web
npm run build --silent
$buildExit = $LASTEXITCODE
Pop-Location
if ($buildExit -ne 0) { throw "The web app build failed; see the messages above." }

Write-Host "3/5 Opening the API and web app windows (close them to stop)..."
Start-Process powershell -ArgumentList "-NoExit", "-Command",
    "`$host.UI.RawUI.WindowTitle = 'LexAdaptive API'; Set-Location '$service'; & '$python' -m uvicorn app.main:app --host 127.0.0.1 --port $ApiPort"
Start-Process powershell -ArgumentList "-NoExit", "-Command",
    "`$host.UI.RawUI.WindowTitle = 'LexAdaptive web app'; Set-Location '$web'; npx vite preview --host 127.0.0.1 --port $WebPort --strictPort"

Write-Host "4/5 Waiting for both to respond..."
$deadline = (Get-Date).AddMinutes(3)
foreach ($url in "http://127.0.0.1:$ApiPort/documents", "http://127.0.0.1:$WebPort/") {
    while ($true) {
        try { Invoke-WebRequest $url -UseBasicParsing -TimeoutSec 5 | Out-Null; break }
        catch {
            if ((Get-Date) -gt $deadline) { throw "Timed out waiting for $url. Check the API and web app windows." }
            Start-Sleep -Seconds 1
        }
    }
}

Write-Host "5/5 Warming up the models..."
$body = @{ question = "What is the capital of France?" } | ConvertTo-Json
$warm = Invoke-RestMethod "http://127.0.0.1:$ApiPort/ask" -Method Post -ContentType "application/json" -Body $body -TimeoutSec 300
$docs = Invoke-RestMethod "http://127.0.0.1:$ApiPort/documents"
Write-Host ("    warm-up question abstained: {0}; documents indexed: {1}" -f $warm.abstained, @($docs).Count)

Write-Host ""
Write-Host "Ready. Open http://127.0.0.1:$WebPort/ (an InPrivate window keeps the conversation list empty)."
Write-Host "API documentation: http://127.0.0.1:$ApiPort/docs"
