# Momo Koyori（SAPI 5 の音声）を、この PC に入れる。-Uninstall を付けると外す。
# 音声の登録には管理者権限が要るので、足りなければ確認の画面（UAC）を出して実行し直す。
param([switch]$Uninstall)
$ErrorActionPreference = 'Stop'

$dest = Join-Path $env:ProgramFiles 'MomoKoyori'
$dll = Join-Path $dest 'momors_sapi.dll'
$built = Join-Path $PSScriptRoot '..\..\target\release\momors_sapi.dll'
$koyori = if ($env:KOYORI_NANO_DIR) { $env:KOYORI_NANO_DIR } else { Join-Path $PSScriptRoot '..\momors-speech\vendor\koyori-nano' }

$identity = [Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()
if (-not $identity.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    if (-not $Uninstall -and -not (Test-Path $built)) {
        Write-Host "$built がありません。先に task sapi:build でビルドしてください。"
        exit 1
    }
    $arguments = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$PSCommandPath`"")
    if ($Uninstall) { $arguments += '-Uninstall' }
    try {
        $process = Start-Process (Get-Process -Id $PID).Path -ArgumentList $arguments -Verb RunAs -WindowStyle Hidden -Wait -PassThru
    } catch {
        Write-Host "管理者として実行できませんでした: $_"
        exit 1
    }
    if ($process.ExitCode -ne 0) {
        Write-Host "失敗しました（終了コード $($process.ExitCode)）。"
    } elseif ($Uninstall) {
        Write-Host '「Momo Koyori」を外しました。'
    } else {
        Write-Host '「Momo Koyori」を入れました。読み上げソフトを起動し直すと、SAPI 5 の音声の一覧に出ます。'
    }
    exit $process.ExitCode
}

function Invoke-Regsvr32([string[]]$Options) {
    $process = Start-Process (Join-Path $env:SystemRoot 'System32\regsvr32.exe') -ArgumentList ($Options + "`"$dll`"") -Wait -PassThru
    if ($process.ExitCode -ne 0) { exit $process.ExitCode }
}

# 読み上げソフトが使っている DLL は消せないが、名前は変えられる。使い終わったものはここで消す。
function Move-OldDll {
    Get-ChildItem $dest -Filter '*.old' -ErrorAction SilentlyContinue | Remove-Item -Force -ErrorAction SilentlyContinue
    if (Test-Path $dll) { Rename-Item $dll "$([guid]::NewGuid()).old" }
    Get-ChildItem $dest -Filter '*.old' -ErrorAction SilentlyContinue | Remove-Item -Force -ErrorAction SilentlyContinue
}

if ($Uninstall) {
    # MOMO のインストーラで入れた音声が登録されていれば、そちらは残す。
    $server = 'HKLM:\SOFTWARE\Classes\CLSID\{7C5A3B1E-92D4-4F0B-A6C8-3E1D5F7B9A24}\InprocServer32'
    $registered = (Get-ItemProperty $server -ErrorAction SilentlyContinue).'(default)'
    if ((Test-Path $dll) -and $registered -eq $dll) { Invoke-Regsvr32 '/s', '/u' }
    Move-OldDll
    Remove-Item (Join-Path $dest 'licenses') -Recurse -Force -ErrorAction SilentlyContinue
    # 使用中の DLL が残っていれば、フォルダーも残る。
    if ((Test-Path $dest) -and -not (Get-ChildItem $dest)) { Remove-Item $dest }
    exit 0
}

$licenses = New-Item (Join-Path $dest 'licenses') -ItemType Directory -Force
Move-OldDll
Copy-Item $built $dll
# 何を添えるかは momors-speech の NOTICE.md にある。文書どうしのリンクが切れないよう、元の並びのまま写す。
Get-ChildItem $licenses | Remove-Item -Recurse -Force
Copy-Item (Join-Path $PSScriptRoot '..\..\..\LICENSE') (Join-Path $licenses 'momo-LICENSE.txt')
Copy-Item (Join-Path $PSScriptRoot '..\momors-speech\NOTICE.md') $licenses
Copy-Item (Join-Path $PSScriptRoot '..\momors-speech\licenses') $licenses -Recurse
foreach ($file in 'LICENSE', 'NOTICE', 'LICENSE-model.md', 'LICENSING.md', 'THIRD_PARTY_NOTICES.md',
    'speakers\koyori\NOTICE.md', 'speakers\koyori\tatoeba.tsv', 'models\frontend\DICTIONARY-COPYING.txt') {
    $to = Join-Path (Join-Path $licenses 'Koyori-TTS-Nano') $file
    New-Item (Split-Path $to) -ItemType Directory -Force | Out-Null
    Copy-Item (Join-Path $koyori $file) $to
}
Invoke-Regsvr32 '/s'
exit 0
