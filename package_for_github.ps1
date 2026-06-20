$ErrorActionPreference = "Stop"

$Source = Split-Path -Parent $MyInvocation.MyCommand.Path
$DestinationRoot = "D:\for github"
$Destination = Join-Path $DestinationRoot "MangaLocalizer"

$ExcludedDirectories = @(
  ".git",
  ".venv",
  "__pycache__",
  ".pytest_cache",
  ".mypy_cache",
  ".ruff_cache",
  "input",
  "output",
  "data",
  "models\llm"
)

$ExcludedExtensions = @(
  ".pyc",
  ".pyo",
  ".onnx",
  ".pt",
  ".pth",
  ".safetensors",
  ".gguf"
)

if (-not (Test-Path -LiteralPath $DestinationRoot)) {
  New-Item -ItemType Directory -Path $DestinationRoot | Out-Null
}

if (Test-Path -LiteralPath $Destination) {
  Remove-Item -LiteralPath $Destination -Recurse -Force
}

New-Item -ItemType Directory -Path $Destination | Out-Null

Get-ChildItem -LiteralPath $Source -Force -Recurse | ForEach-Object {
  $relative = $_.FullName.Substring($Source.Length).TrimStart("\")
  if (-not $relative) { return }

  foreach ($dir in $ExcludedDirectories) {
    if ($relative -eq $dir -or
        $relative.StartsWith("$dir\") -or
        $relative.EndsWith("\$dir") -or
        $relative.Contains("\$dir\")) {
      return
    }
  }

  if (-not $_.PSIsContainer -and $ExcludedExtensions -contains $_.Extension.ToLowerInvariant()) {
    return
  }

  $target = Join-Path $Destination $relative
  if ($_.PSIsContainer) {
    New-Item -ItemType Directory -Path $target -Force | Out-Null
  } else {
    $parent = Split-Path -Parent $target
    if (-not (Test-Path -LiteralPath $parent)) {
      New-Item -ItemType Directory -Path $parent -Force | Out-Null
    }
    Copy-Item -LiteralPath $_.FullName -Destination $target -Force
  }
}

foreach ($runtimeDir in @("input", "output", "data", "models\llm")) {
  New-Item -ItemType Directory -Path (Join-Path $Destination $runtimeDir) -Force | Out-Null
  Set-Content -LiteralPath (Join-Path $Destination "$runtimeDir\.gitkeep") -Value "" -Encoding ASCII
}

Write-Host "Packaged MangaLocalizer for GitHub:"
Write-Host $Destination
