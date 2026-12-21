# Deploy the committed HEAD to a Hugging Face Space (Docker SDK).
#
#   .\scripts\deploy-hf.ps1 -Space <hf-username>/<space-name>
#   .\scripts\deploy-hf.ps1 -Space <hf-username>/<space-name> -DryRun
#
# Why a snapshot instead of pushing this repo's history: Hugging Face rejects
# binary files that are not stored through LFS/Xet, and this repo's history
# already has checkpoints committed as plain blobs. So the script exports HEAD
# into a temp folder, makes a fresh one-commit repo there with the weights in
# LFS and the Spaces config header on the README, and force-pushes that. This
# repo and its GitHub remote are left untouched.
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

$root = (git rev-parse --show-toplevel).Trim()
if (git -C $root status --porcelain) {
    Write-Warning "You have uncommitted changes; only what is committed (HEAD) gets deployed."
}
$rev = (git -C $root rev-parse --short HEAD).Trim()

$tmp = Join-Path ([IO.Path]::GetTempPath()) ("hf-space-" + [Guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory -Path $tmp | Out-Null

try {
    # Export tracked files only (no db.sqlite3, staticfiles/, venvs, ...).
    $tar = Join-Path $tmp 'src.tar'
    git -C $root archive --format=tar -o $tar HEAD
    tar -xf $tar -C $tmp
    Remove-Item $tar

    # The PyTorch checkpoint is only a fallback; the app serves from the
    # NumPy weights (checkpoints/model_weights.npz).
    Remove-Item (Join-Path $tmp 'checkpoints/model.pt') -ErrorAction SilentlyContinue

    # Spaces reads its config from YAML front matter at the top of README.md.
    $utf8 = New-Object System.Text.UTF8Encoding($false)
    $emoji = [char]::ConvertFromUtf32(0x1F3AD)
    $header = @"
---
title: Character-Level Mini-GPT
emoji: $emoji
colorFrom: indigo
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
short_description: A tiny GPT built from scratch, trained on Shakespeare
---

"@
    $readme = Join-Path $tmp 'README.md'
    [IO.File]::WriteAllText($readme, ($header -replace "`r`n", "`n") + [IO.File]::ReadAllText($readme), $utf8)
    [IO.File]::WriteAllText((Join-Path $tmp '.gitattributes'), "*.npz filter=lfs diff=lfs merge=lfs -text`n*.pt filter=lfs diff=lfs merge=lfs -text`n", $utf8)

    Push-Location $tmp
    try {
        git init -q -b main
        git lfs install --local | Out-Null
        git add -A
        git commit -q -m "Deploy $rev"
        if ($DryRun) {
            git lfs ls-files
            git ls-files | Measure-Object | ForEach-Object { "$($_.Count) files in snapshot" }
            Get-Content README.md -TotalCount 12
            return
        }
        Write-Host "Pushing $rev to https://huggingface.co/spaces/$Space ..."
        git push --force "https://huggingface.co/spaces/$Space" main
        if ($LASTEXITCODE -ne 0) { throw "git push failed (exit $LASTEXITCODE)" }
    }
    finally { Pop-Location }

    $sub = $Space.Replace('/', '-').Replace('_', '-').Replace('.', '-').ToLower()
    Write-Host ""
    Write-Host "Pushed. The Space builds for a few minutes; watch it at:"
    Write-Host "  https://huggingface.co/spaces/$Space"
    Write-Host "Direct app URL (best for a resume):"
    Write-Host "  https://$sub.hf.space"
}
finally {
    Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
}
