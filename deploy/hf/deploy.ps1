# Athena -> Hugging Face Space (Architecture B). Run from the REPO ROOT.
#
# One-time prereq:  .\.venv\Scripts\hf.exe auth login      (paste a WRITE-scoped token)
# Deploy / redeploy: .\deploy\hf\deploy.ps1 <your-hf-username>
#
# Ships only the runtime (src, app, requirements, the prebuilt Chroma index, and the
# sparse-weights file for Hybrid mode). hf upload auto-tracks the >10MB files as LFS.
param([Parameter(Mandatory = $true)][string]$User)
$ErrorActionPreference = "Stop"
$hf = ".\.venv\Scripts\hf.exe"
$Repo = "$User/athena"

Write-Host "== Creating Space $Repo (cpu-basic / streamlit, idempotent) =="
& $hf repos create $Repo --type space --space-sdk streamlit --flavor cpu-basic --public --exist-ok

Write-Host "== Uploading runtime files =="
& $hf upload $Repo . --repo-type space --commit-message "Athena runtime" `
    --include "src/**" --include "app/**" --include "requirements.txt" `
    --include "data/chroma/**" --include "data/corpus/sparse_weights.jsonl" `
    --exclude "**/__pycache__/**"

Write-Host "== Uploading Space README (YAML config) + theme =="
& $hf upload $Repo deploy/hf/README.md   README.md              --repo-type space --commit-message "Space config"
& $hf upload $Repo deploy/hf/config.toml .streamlit/config.toml --repo-type space --commit-message "Space theme"

Write-Host ""
Write-Host "Pushed. Set these in Settings -> https://huggingface.co/spaces/$Repo/settings :"
Write-Host "  [Secret]    GOOGLE_API_KEY         = <your pay-as-you-go Gemini key>"
Write-Host "  [Variable]  LLM_BACKEND            = gemini"
Write-Host "  [Variable]  AGENT_RETRIEVER        = dense"
Write-Host "  [Variable]  ATHENA_DAILY_LLM_CAP   = 40"
Write-Host "  [Variable]  ATHENA_SESSION_LLM_CAP = 5"
Write-Host ""
Write-Host "App URL (after build): https://$User-athena.hf.space"
