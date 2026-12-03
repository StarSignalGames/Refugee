# Assembles the Ruby folder that ships beside the game's exe:
#
#   <Destination>\ruby\refugee_ruby.dll        the bridge (built with the GNU target)
#   <Destination>\ruby\scripts\*.rb            the game's Ruby scripts
#   <Destination>\ruby\runtime\bin\            Ruby's DLL and ruby_builtin_dlls\ (libgmp, manifest)
#   <Destination>\ruby\runtime\lib\ruby\       Ruby's standard library and gems
#
# Run after building the bridge (see README.md). Players then need no Ruby install: the game finds
# this folder beside its exe.
#
# Usage: .\ship_ruby.ps1 -Destination "C:\path\to\game" [-RubyInstall "C:\Ruby40-x64"]

param(
    [Parameter(Mandatory = $true)] [string] $Destination,
    [string] $RubyInstall = "C:\Ruby40-x64",
    [string] $ScriptsFrom = ""
)

$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $ScriptsFrom) {
    $ScriptsFrom = Join-Path $here "..\RefugeeLab\assets\ruby\scripts"
}

$bridge = Join-Path $here "target\x86_64-pc-windows-gnu\release\refugee_ruby.dll"
if (-not (Test-Path $bridge)) {
    throw "Bridge DLL not found at $bridge. Build it first: cargo build --release --target x86_64-pc-windows-gnu"
}
$runtimeBin = Join-Path $RubyInstall "bin"
$dll = Join-Path $runtimeBin "x64-ucrt-ruby400.dll"
if (-not (Test-Path $dll)) {
    throw "Ruby's DLL not found at $dll. Pass -RubyInstall."
}

$ruby = Join-Path $Destination "ruby"
$bin = Join-Path $ruby "runtime\bin"
$lib = Join-Path $ruby "runtime\lib"
New-Item -ItemType Directory -Force -Path $bin, $lib, (Join-Path $ruby "scripts") | Out-Null

Copy-Item $bridge $ruby -Force
Copy-Item (Join-Path $ScriptsFrom "*.rb") (Join-Path $ruby "scripts") -Force
$PongFrom = Join-Path (Split-Path $ScriptsFrom) "pong"
if (Test-Path $PongFrom) { Copy-Item $PongFrom (Join-Path $ruby "pong") -Recurse -Force }
Copy-Item $dll $bin -Force
# The DLL's side-by-side assembly (libgmp, libwinpthread, the manifest) must sit in this folder.
Copy-Item (Join-Path $runtimeBin "ruby_builtin_dlls") $bin -Recurse -Force
Copy-Item (Join-Path $RubyInstall "lib\ruby") $lib -Recurse -Force

Write-Host "Ruby folder assembled at $ruby"
