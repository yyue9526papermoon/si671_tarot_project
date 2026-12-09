$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$experiment = $PSScriptRoot
$stateFile = Join-Path $experiment 'runtime\followup_state.json'
$py = 'E:\糖尿病研究\evidence_fusion_v1\.venv\Scripts\python.exe'
$env:PYTHONUTF8 = '1'

function Set-ExperimentStage([string]$stage, [string]$detail = '') {
    $state = @{ stage = $stage; detail = $detail; time_utc = [DateTime]::UtcNow.ToString('o') }
    [IO.File]::WriteAllText($stateFile, ($state | ConvertTo-Json -Compress), [Text.UTF8Encoding]::new($false))
    Write-Output ("{0} {1}" -f $stage, $detail)
}

try {
    $raw = Join-Path $experiment 'results\rq4_readings.jsonl'
    $n = 0
    if (Test-Path -LiteralPath $raw) { $n = [IO.File]::ReadAllLines($raw).Length }
    if ($n -lt 48) {
        Set-ExperimentStage 'rq4_generation' "Resuming at $n saved readings."
        $exe = Join-Path $experiment 'runtime\llama-b12977\llama-server.exe'
        $arguments = @('-m','runtime/Qwen3.5-2B-Q4_K_M.gguf','--host','127.0.0.1','--port','18931','-t','6','-c','512','-b','128','-ub','64','--parallel','1','--reasoning','off','--alias','tarot-qwen','--cache-ram','0','--no-cache-prompt')
        $tag = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmss')
        $stdout = Join-Path $experiment "runtime\inference-$tag.out.log"
        $stderr = Join-Path $experiment "runtime\inference-$tag.err.log"
        $server = Start-Process -FilePath $exe -WorkingDirectory $experiment -ArgumentList $arguments -WindowStyle Hidden -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru
        [IO.File]::WriteAllText((Join-Path $experiment 'runtime\server_pid.txt'), [string]$server.Id)
        try {
            $ready = $false
            for ($i = 0; $i -lt 30; $i++) {
                if ($server.HasExited) { Get-Content -LiteralPath $stderr -Tail 20; throw 'Local server exited while loading' }
                try {
                    $response = Invoke-RestMethod -Uri 'http://127.0.0.1:18931/health' -TimeoutSec 2
                    if ($response.status -eq 'ok') { $ready = $true; break }
                } catch {}
                Start-Sleep -Seconds 1
            }
            if (-not $ready) { throw 'Timed out waiting for local inference' }
            & $py -B -u .\local_generate.py --generate-only
            if ($LASTEXITCODE -ne 0) { throw 'Generation paused. Check the worker and inference logs.' }
        } finally {
            if (-not $server.HasExited) {
                Stop-Process -Id $server.Id
                $server.WaitForExit()
            }
        }
    }

    if (-not (Test-Path -LiteralPath .\results\rq4.json)) {
        Set-ExperimentStage 'rq4_scoring'
        & $py -B -u .\local_generate.py --score-only
        if ($LASTEXITCODE -ne 0) { throw 'RQ4 generation was saved but scoring failed.' }
    }
    if (-not (Test-Path -LiteralPath .\results\rq23.json)) {
        Set-ExperimentStage 'rq123_analysis'
        & $py -B -u .\run_rq123.py --section all
        if ($LASTEXITCODE -ne 0) { throw 'RQ1-RQ3 analysis failed.' }
    }

    Set-ExperimentStage 'rendering_report'
    & $py -B -u .\summarize.py
    if ($LASTEXITCODE -ne 0) { throw 'The numerical results are saved but report rendering failed.' }
    Set-ExperimentStage 'complete'
} catch {
    Set-ExperimentStage 'failed' $_.Exception.Message
    exit 1
}