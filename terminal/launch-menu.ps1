param([switch]$List, [int]$Start = 0, [string]$Tool = '', [switch]$Plan)

$ErrorActionPreference = 'Stop'
$Term = $PSScriptRoot
$Root = Split-Path -Parent $Term
$Server = Join-Path $Term 'serve\server.py'
$Runner = Join-Path $Term 'run-selected-config.bat'

# Agent CLIs the launcher checks for and can open.  A missing one is shown as not found and is never run.
$ToolNames = @('omp', 'opencode', 'codex', 'claude', 'gemini', 'aider', 'cursor-agent', 'qwen')

function Get-Configs {
    Get-ChildItem -LiteralPath $Term -Filter 'strata-*.json' -File |
        Sort-Object Name |
        ForEach-Object {
            try {
                $j = Get-Content -LiteralPath $_.FullName -Raw -Encoding UTF8 | ConvertFrom-Json
            } catch {
                Write-Warning "Skip $($_.Name): $_"
                return
            }
            $model = $null
            $a = @($j.args)
            for ($i = 0; $i -lt $a.Count - 1; $i++) {
                if ($a[$i] -eq '--model') { $model = $a[$i + 1] }
            }
            [pscustomobject]@{
                Name      = if ($j.display_name) { [string] $j.display_name } else { $_.BaseName }
                Path      = $_.FullName
                Port      = if ($j.port) { [int] $j.port } else { 8080 }
                Model     = $model
                ModelName = if ($j.model_name) { [string] $j.model_name } else { $_.BaseName }
                Kind      = 'Model'
            }
        }
}

function Get-Tools {
    foreach ($name in $ToolNames) {
        $c = Get-Command $name -ErrorAction SilentlyContinue
        [pscustomobject]@{
            Name      = $name
            Available = [bool] $c
            Path      = if ($c) { $c.Source } else { $null }
            Kind      = 'Tool'
        }
    }
}

function Format-Entry {
    param($item, [int] $number, [int] $recommended)
    $mark = if ($number -eq $recommended) { '  [recommended]' } else { '' }
    if ($item.Kind -eq 'Tool') {
        if ($item.Available) { return "{0,2}. {1,-16} found: {2}{3}" -f $number, $item.Name, $item.Path, $mark }
        return "{0,2}. {1,-16} NOT FOUND{2}" -f $number, $item.Name, $mark
    }
    $where = if ($item.Model) {
        if (Test-Path -LiteralPath $item.Model) { 'model ok' } else { 'MODEL MISSING' }
    } else { 'no model path' }
    "{0,2}. {1,-56} port {2,-5} {3}{4}" -f $number, $item.Name, $item.Port, $where, $mark
}

function Stop-OnPort {
    param([int] $Port)
    $conn = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $conn) { Write-Host "Nothing is listening on port $Port." -ForegroundColor Yellow; return }
    $p = Get-Process -Id $conn.OwningProcess -ErrorAction SilentlyContinue
    if (-not $p) { Write-Host "Port $Port is held by PID $($conn.OwningProcess), which is gone." -ForegroundColor Yellow; return }
    Write-Host "Stopping $($p.ProcessName) (PID $($p.Id)) on port $Port ..." -ForegroundColor Yellow
    Stop-Process -Id $p.Id -Force
}

function Select-From {
    param($Items, [int] $Default, [string] $Title, [switch] $AllowStop)
    while ($true) {
        Clear-Host
        Write-Host $Title -ForegroundColor Cyan
        Write-Host ''
        for ($i = 0; $i -lt $Items.Count; $i++) { Write-Host (Format-Entry $Items[$i] ($i + 1) $Default) }
        Write-Host ''
        if ($AllowStop) { Write-Host ' S. Stop the server on a port' }
        Write-Host ' 0. Exit'
        Write-Host ''
        $a = Read-Host "Choose [Enter = $Default]"
        if (-not $a) { return $Default - 1 }
        if ($a -eq '0') { return -1 }
        if ($AllowStop -and $a -match '^(?i:s)$') {
            $port = Read-Host 'Port to stop (Enter for 8080)'
            if (-not $port) { $port = '8080' }
            $n = 0
            if ([int]::TryParse($port, [ref] $n)) { Stop-OnPort $n } else { Write-Host 'Not a port number.' -ForegroundColor Red }
            Read-Host 'Press Enter' | Out-Null
            continue
        }
        $n = 0
        if ([int]::TryParse($a, [ref] $n) -and $n -ge 1 -and $n -le $Items.Count) { return $n - 1 }
        Write-Host 'Unknown choice.' -ForegroundColor Red
        Start-Sleep -Milliseconds 600
    }
}

function Get-RecommendedConfig {
    param($Configs)
    for ($i = 0; $i -lt $Configs.Count; $i++) {
        if ($Configs[$i].Name -match 'UD-Q4_K_XL' -and $Configs[$i].Name -match 'omp LoRA' -and $Configs[$i].Model -and (Test-Path -LiteralPath $Configs[$i].Model)) { return $i + 1 }
    }
    for ($i = 0; $i -lt $Configs.Count; $i++) {
        if ($Configs[$i].Name -match 'omp LoRA' -and $Configs[$i].Model -and (Test-Path -LiteralPath $Configs[$i].Model)) { return $i + 1 }
    }
    for ($i = 0; $i -lt $Configs.Count; $i++) {
        if ($Configs[$i].Name -match 'LoRA' -and $Configs[$i].Model -and (Test-Path -LiteralPath $Configs[$i].Model)) { return $i + 1 }
    }
    for ($i = 0; $i -lt $Configs.Count; $i++) {
        if ($Configs[$i].Name -match 'nvfp4' -and $Configs[$i].Name -match 'MTP' -and $Configs[$i].Name -notmatch 'DFlash2') { return $i + 1 }
    }
    for ($i = 0; $i -lt $Configs.Count; $i++) {
        if ($Configs[$i].Name -match 'GSQ-RCO' -and $Configs[$i].Name -match 'MTP' -and $Configs[$i].Name -match '256K' -and $Configs[$i].Name -notmatch 'DFlash2') { return $i + 1 }
    }
    for ($i = 0; $i -lt $Configs.Count; $i++) {
        if ($Configs[$i].Name -match 'GSQ-RCO' -and $Configs[$i].Name -match 'MTP' -and $Configs[$i].Name -notmatch 'DFlash2') { return $i + 1 }
    }
    for ($i = 0; $i -lt $Configs.Count; $i++) { if ($Configs[$i].Model -and (Test-Path -LiteralPath $Configs[$i].Model)) { return $i + 1 } }
    return 1
}

function Get-RecommendedTool {
    param($Tools)
    for ($i = 0; $i -lt $Tools.Count; $i++) { if ($Tools[$i].Name -eq 'omp' -and $Tools[$i].Available) { return $i + 1 } }
    for ($i = 0; $i -lt $Tools.Count; $i++) { if ($Tools[$i].Available) { return $i + 1 } }
    return 1
}

function Get-Provider {
    param($Config)
    if ($Config.Port -eq 8080) { return 'polystrata' }
    if ($Config.Port -eq 8090) { return 'polystrata8090' }
    return "polystrata$($Config.Port)"
}

function Ensure-Model {
    param($Config)
    if ($Config.Model -and -not (Test-Path -LiteralPath $Config.Model)) {
        Write-Host "Model file not found: $($Config.Model)" -ForegroundColor Red
        return $false
    }
    $conn = Get-NetTCPConnection -LocalPort $Config.Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($conn) {
        Write-Host "A server is already listening on port $($Config.Port); using it." -ForegroundColor Yellow
        return $true
    }
    if ($Plan) { Write-Host "[plan] start model: $($Config.Name) on port $($Config.Port)"; return $true }
    Start-Process -FilePath $Runner -ArgumentList @($Config.Path, [string] $Config.Port) -WorkingDirectory $Term
    Write-Host "Starting $($Config.Name) on port $($Config.Port) ..."
    for ($i = 0; $i -lt 180; $i++) {
        Start-Sleep -Seconds 1
        if (Get-NetTCPConnection -LocalPort $Config.Port -State Listen -ErrorAction SilentlyContinue) {
            Write-Host 'Model server is ready.' -ForegroundColor Green
            return $true
        }
        if ($i % 10 -eq 9) { Write-Host "  still loading ($($i + 1) s) ..." }
    }
    Write-Host 'Timed out waiting for the model server.' -ForegroundColor Red
    return $false
}

function Start-Agent {
    param($Agent, $Config)
    if (-not $Agent.Available) {
        Write-Host "'$($Agent.Name)' is not in PATH. Install it first." -ForegroundColor Red
        return
    }
    $provider = Get-Provider $Config
    $modelId = "$provider/$($Config.ModelName)"
    $baseUrl = "http://127.0.0.1:$($Config.Port)/v1"
    if ($Agent.Name -eq 'omp') {
        $command = "Set-Location -LiteralPath '$Root'; omp --model '$modelId'"
    } else {
        $command = "Set-Location -LiteralPath '$Root'; " +
                   "`$env:OPENAI_BASE_URL='$baseUrl'; `$env:OPENAI_API_KEY='local'; " +
                   "`$env:OPENAI_MODEL='$($Config.ModelName)'; $($Agent.Name)"
    }
    if ($Plan) { Write-Host "[plan] agent: $command"; return }
    Start-Process -FilePath 'powershell.exe' -ArgumentList @('-NoExit', '-Command', $command) -WorkingDirectory $Root
    Write-Host "Opened $($Agent.Name) with model $modelId." -ForegroundColor Green
}

$configs = @(Get-Configs)
$tools = @(Get-Tools)

if ($List) {
    $rc = Get-RecommendedConfig $configs
    $rt = Get-RecommendedTool $tools
    for ($i = 0; $i -lt $configs.Count; $i++) { Format-Entry $configs[$i] ($i + 1) $rc }
    for ($i = 0; $i -lt $tools.Count; $i++) { Format-Entry $tools[$i] ($i + 1) $rt }
    return
}

if ($Tool) {
    $t = $tools | Where-Object { $_.Name -eq $Tool } | Select-Object -First 1
    if (-not $t) { Write-Host "Unknown tool '$Tool'. Known: $($ToolNames -join ', ')" -ForegroundColor Red; exit 2 }
    if (-not $t.Available) { Write-Host "'$Tool' is not in PATH." -ForegroundColor Red; exit 1 }
    Start-Process -FilePath 'powershell.exe' -ArgumentList @('-NoExit', '-Command', "Set-Location -LiteralPath '$Root'; $Tool") -WorkingDirectory $Root
    return
}

if ($Start -ge 1) {
    if ($Start -gt $configs.Count) { Write-Host "No config $Start." -ForegroundColor Red; exit 2 }
    Ensure-Model $configs[$Start - 1] | Out-Null
    return
}

# Guided flow: model, then agent, then start the agent with that model.
$mi = Select-From $configs (Get-RecommendedConfig $configs) 'Choose a model' -AllowStop
if ($mi -lt 0) { return }
$model = $configs[$mi]
if (-not (Ensure-Model $model)) { Read-Host 'Press Enter' | Out-Null; return }

$ti = Select-From $tools (Get-RecommendedTool $tools) 'Choose an agent'
if ($ti -lt 0) { return }
Start-Agent $tools[$ti] $model
Read-Host 'Press Enter to close the launcher' | Out-Null
