$ErrorActionPreference = "Stop"

$repo = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $repo

$key = Read-Host "Paste OPENAI_API_KEY"
if (-not $key -or -not $key.StartsWith("sk-")) {
  Write-Host "That does not look like an OpenAI API key." -ForegroundColor Red
  exit 1
}

$envPath = Join-Path $repo ".env"
$existing = @{}
if (Test-Path $envPath) {
  Get-Content $envPath | ForEach-Object {
    if ($_ -match "^\s*([^#][^=]+)=(.*)$") {
      $existing[$matches[1].Trim()] = $matches[2]
    }
  }
}

$existing["OPENAI_API_KEY"] = $key
$existing["AIRA_CHAT_MODEL"] = $existing["AIRA_CHAT_MODEL"] ?? "gpt-4o-mini"
$existing["AIRA_TRANSCRIBE_MODEL"] = $existing["AIRA_TRANSCRIBE_MODEL"] ?? "whisper-1"
$existing["AIRA_TTS_MODEL"] = $existing["AIRA_TTS_MODEL"] ?? "tts-1"
$existing["AIRA_TTS_VOICE"] = $existing["AIRA_TTS_VOICE"] ?? "nova"

$existing.GetEnumerator() |
  Sort-Object Name |
  ForEach-Object { "$($_.Name)=$($_.Value)" } |
  Set-Content -Path $envPath -Encoding UTF8

Write-Host "Saved local .env. This file is gitignored." -ForegroundColor Green
