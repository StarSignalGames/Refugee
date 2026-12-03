# Compiles the GLSL shaders to SPIR-V with glslc from the Vulkan SDK.
# The .spv files are committed and embedded in the engine with include_bytes!.
$glslc = Join-Path $env:VULKAN_SDK 'Bin\glslc.exe'
Set-Location $PSScriptRoot
foreach ($f in Get-ChildItem -Include *.vert, *.frag, *.comp -Path .) {
    & $glslc $f.FullName -o "$($f.FullName).spv"
    if ($LASTEXITCODE -ne 0) { throw "glslc failed for $($f.Name)" }
    Write-Host "compiled $($f.Name)"
}
