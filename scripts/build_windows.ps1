param(
    [string]$OutputDirectory = ""
)

$ErrorActionPreference = "Stop"

$repoRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot ".."))
$buildDirectory = if ($OutputDirectory) {
    [IO.Path]::GetFullPath((Join-Path $repoRoot $OutputDirectory))
} else {
    Join-Path $repoRoot "build"
}
$preferredCompiler = "C:\Program Files\MinGW\bin\g++.exe"

if (Test-Path -LiteralPath $preferredCompiler) {
    $compiler = $preferredCompiler
} else {
    $compiler = (Get-Command g++ -ErrorAction Stop).Source
}

[IO.Directory]::CreateDirectory($buildDirectory) | Out-Null

$commonArguments = @(
    "-std=c++17",
    "-O2",
    "-Wall",
    "-Wextra",
    "-Wpedantic",
    "-static",
    "-static-libgcc",
    "-static-libstdc++",
    "-I$($repoRoot)\include",
    "$($repoRoot)\src\cluster.cpp",
    "$($repoRoot)\src\counterfactual.cpp",
    "$($repoRoot)\src\crud_store.cpp",
    "$($repoRoot)\src\entity_memory.cpp",
    "$($repoRoot)\src\hindsight.cpp",
    "$($repoRoot)\src\policies.cpp",
    "$($repoRoot)\src\replica_bundle.cpp",
    "$($repoRoot)\src\remote_kv.cpp",
    "$($repoRoot)\src\workload.cpp"
)

& $compiler @commonArguments "$($repoRoot)\src\main.cpp" -o "$buildDirectory\hotbucket_sim.exe"
if ($LASTEXITCODE -ne 0) {
    throw "Failed to build hotbucket_sim.exe"
}

& $compiler @commonArguments "$($repoRoot)\tests\test_main.cpp" -o "$buildDirectory\hotbucket_tests.exe"
if ($LASTEXITCODE -ne 0) {
    throw "Failed to build hotbucket_tests.exe"
}

Write-Output "Built: $buildDirectory\hotbucket_sim.exe"
Write-Output "Built: $buildDirectory\hotbucket_tests.exe"

& $compiler @commonArguments "$($repoRoot)\tests\test_remote_kv.cpp" -o "$buildDirectory\hotbucket_remote_kv_tests.exe"
if ($LASTEXITCODE -ne 0) {
    throw "Failed to build hotbucket_remote_kv_tests.exe"
}
Write-Output "Built: $buildDirectory\hotbucket_remote_kv_tests.exe"

& $compiler @commonArguments "$($repoRoot)\scripts\hindsight_main.cpp" -o "$buildDirectory\hotbucket_hindsight.exe"
if ($LASTEXITCODE -ne 0) { throw "Failed to build hotbucket_hindsight.exe" }
& $compiler @commonArguments "$($repoRoot)\tests\test_hindsight.cpp" -o "$buildDirectory\hotbucket_hindsight_tests.exe"
if ($LASTEXITCODE -ne 0) { throw "Failed to build hotbucket_hindsight_tests.exe" }
Write-Output "Built: $buildDirectory\hotbucket_hindsight.exe"
Write-Output "Built: $buildDirectory\hotbucket_hindsight_tests.exe"
