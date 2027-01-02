# Momo Koyori（SAPI 5 の音声）を、この PC に入れる。-Uninstall を付けると外す。
# 配布用の ZIP（task dist:speech）の sapi フォルダーに入り、install-voice.cmd と uninstall-voice.cmd から呼ばれる。
# 音声の登録には管理者権限が要るので、足りなければ確認の画面（UAC）を出して実行し直す。
# Windows に初めから入っている PowerShell 5.1 でも動くこと（日本語を読めるように、BOM を残す）。
#
# -Force を付けると、MOMO のインストーラで入れた音声があっても、こちらに切り替える（開発用）。
param([switch]$Uninstall, [switch]$Force)
$ErrorActionPreference = 'Stop'

$dest = Join-Path $env:ProgramFiles 'MomoKoyori'
$dll = Join-Path $dest 'bin\momors_sapi.dll'
$package = Split-Path $PSScriptRoot

# 登録は1つだけなので、MOMO のインストーラで入れた音声が登録されていれば、そちらを残す。
$server = 'HKLM:\SOFTWARE\Classes\CLSID\{7C5A3B1E-92D4-4F0B-A6C8-3E1D5F7B9A24}\InprocServer32'
$registered = (Get-ItemProperty $server -ErrorAction SilentlyContinue).'(default)'
$installer = $registered -and $registered -ne $dll -and (Test-Path -LiteralPath $registered)

if ($Uninstall) {
    if (-not (Test-Path $dest)) {
        if ($installer) {
            Write-Host 'この PC の「Momo Koyori」は、MOMO のインストーラーで入れたものです。外すときは、Windows の「設定」の「アプリ」から行ってください。'
        } else {
            Write-Host '「Momo Koyori」は入っていません。'
        }
        exit 0
    }
} else {
    if ($installer -and -not $Force) {
        Write-Host 'MOMO のインストーラーで入れた「Momo Koyori」が、すでに使えるようになっています。何も変更しませんでした。'
        exit 0
    }
    foreach ($file in 'sapi\momors_sapi.dll', 'data\braille_basic_medium.mbm', 'data\accent_basic.mba', 'licenses') {
        if (-not (Test-Path -LiteralPath (Join-Path $package $file))) {
            Write-Host "$file が見つかりません。ZIP ファイルをすべて展開してから、もう一度実行してください。"
            exit 1
        }
    }
}

function Show-Result([int]$Code) {
    if ($Code -ne 0) {
        Write-Host "失敗しました（終了コード $Code）。"
    } elseif ($Uninstall) {
        Write-Host '「Momo Koyori」を外しました。'
    } else {
        Write-Host '「Momo Koyori」を入れました。読み上げソフトを起動し直すと、SAPI 5 の音声の一覧に出ます。'
    }
    exit $Code
}

$identity = [Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()
if (-not $identity.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    $arguments = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$PSCommandPath`"")
    if ($Uninstall) { $arguments += '-Uninstall' }
    if ($Force) { $arguments += '-Force' }
    try {
        $process = Start-Process (Get-Process -Id $PID).Path -ArgumentList $arguments -Verb RunAs -WindowStyle Hidden -Wait -PassThru
    } catch {
        Write-Host "管理者として実行できなかったので、何も変更しませんでした: $_"
        exit 1
    }
    Show-Result $process.ExitCode
}

function Invoke-Regsvr32([string[]]$Options) {
    $process = Start-Process (Join-Path $env:SystemRoot 'System32\regsvr32.exe') -ArgumentList ($Options + "`"$dll`"") -Wait -PassThru
    if ($process.ExitCode -ne 0) { Show-Result $process.ExitCode }
}

# 入れてあるものを消す。読み上げソフトが使っている DLL は消せないが、名前は変えられるので、次のときに消す。
function Clear-Installed {
    if (-not (Test-Path $dest)) { return }
    foreach ($file in Get-ChildItem $dest -Recurse -File) {
        try {
            Remove-Item -LiteralPath $file.FullName -Force
        } catch {
            if ($file.Extension -ne '.old') { Rename-Item -LiteralPath $file.FullName "$([guid]::NewGuid()).old" }
        }
    }
    $folders = @(Get-ChildItem $dest -Recurse -Directory | Sort-Object { $_.FullName.Length } -Descending) + (Get-Item $dest)
    foreach ($folder in $folders) {
        if (-not (Get-ChildItem -LiteralPath $folder.FullName -Force)) { Remove-Item -LiteralPath $folder.FullName -Force }
    }
}

if ($Uninstall) {
    if ($registered -eq $dll -and (Test-Path $dll)) { Invoke-Regsvr32 '/s', '/u' }
    Clear-Installed
    Show-Result 0
}

Clear-Installed
New-Item (Split-Path $dll) -ItemType Directory -Force | Out-Null
Copy-Item -LiteralPath (Join-Path $package 'sapi\momors_sapi.dll') $dll
foreach ($folder in 'data', 'licenses') {
    Copy-Item -LiteralPath (Join-Path $package $folder) $dest -Recurse -Force
}
# ダウンロードしたファイルの印が残っていると、DLL を読み込めないことがある。
Get-ChildItem $dest -Recurse -File | Unblock-File
Invoke-Regsvr32 '/s'
Show-Result 0
