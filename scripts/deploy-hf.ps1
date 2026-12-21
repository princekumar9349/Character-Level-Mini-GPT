# Deploy the committed HEAD to a Hugging Face Space (SDK: gradio).
#
#   .\scripts\deploy-hf.ps1 -Space <hf-username>/<space-name>
#   .\scripts\deploy-hf.ps1 -Space <hf-username>/<space-name> -DryRun
#
# The Space only needs app.py, the NumPy inference code, the exported weights
# and the training logs -- not Django, PyTorch or the training corpus. So the
# script copies just those files out of HEAD into a temp folder, adds the
# Space's README header and a two-line requirements.txt, stores the weights
# through LFS (Hugging Face rejects plain binary files), and force-pushes that
# as one commit. This repo and its GitHub remote are left untouched.
#
# Git asks for Hugging Face credentials on the first push: username = your HF
# username, password = an access token with "write" permission
# (https://huggingface.co/settings/tokens). Git Credential Manager saves it.

param(
    [Parameter(Mandatory = $true)]
    [ValidatePattern('^[\w.-]+/[\w.-]+$')]
    [string]$Space,

    # Build the snapshot and show what would be pushed, without pushing.
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'

# Files the Space needs, as paths in the repo.
$files = @(
    'app.py',
    'model/__init__.py',
    'model/config.py',
    'model/numpy_gpt.py',
    'checkpoints/model_weights.npz',
    'checkpoints/model_meta.json',
    'logs/loss_history.json',
    'logs/samples.json'
)
$gradioVersion = '6.34.0'

$root = (git rev-parse --show-toplevel).Trim()
if (git -C $root status --porcelain) {
    Write-Warning "You have uncommitted changes; only what is committed (HEAD) gets deployed."
}
$rev = (git -C $root rev-parse --short HEAD).Trim()

$tmp = Join-Path ([IO.Path]::GetTempPath()) ("hf-space-" + [Guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory -Path $tmp | Out-Null

try {
    $tar = Join-Path $tmp 'src.tar'
    git -C $root archive --format=tar -o $tar HEAD -- $files
    if ($LASTEXITCODE -ne 0) { throw "git archive failed -- is app.py committed?" }
    tar -xf $tar -C $tmp
    Remove-Item $tar

    $utf8 = New-Object System.Text.UTF8Encoding($false)
    $emoji = [char]::ConvertFromUtf32(0x1F3AD)
    $readme = @"
---
title: Character-Level Mini-GPT
emoji: $emoji
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: $gradioVersion
app_file: app.py
pinned: false
short_description: A tiny GPT built from scratch, trained on Shakespeare
---

# Character-Level Mini-GPT

A small GPT-style transformer written from scratch in PyTorch and trained on
Tiny Shakespeare, served here with a pure-NumPy forward pass.

Source code: https://github.com/princekumar9349/Character-Level-Mini-GPT
"@
    [IO.File]::WriteAllText((Join-Path $tmp 'README.md'), ($readme -replace "`r`n", "`n"), $utf8)
    [IO.File]::WriteAllText((Join-Path $tmp 'requirements.txt'), "numpy>=1.26`n", $utf8)
    [IO.File]::WriteAllText((Join-Path $tmp '.gitattributes'), "*.npz filter=lfs diff=lfs merge=lfs -text`n", $utf8)

    Push-Location $tmp
    try {
        git init -q -b main
        git lfs install --local | Out-Null
        git add -A
        git commit -q -m "Deploy $rev"
        if ($DryRun) {
            git ls-files
            Write-Host "LFS:"
            git lfs ls-files
            return
        }
        Write-Host "Pushing $rev to https://huggingface.co/spaces/$Space ..."
        git push --force "https://huggingface.co/spaces/$Space" main
        if ($LASTEXITCODE -ne 0) { throw "git push failed (exit $LASTEXITCODE)" }
    }
    finally { Pop-Location }

    Write-Host ""
    Write-Host "Pushed. The Space takes a minute or two to build; open it at:"
    Write-Host "  https://huggingface.co/spaces/$Space"
}
finally {
    Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
}
