$ErrorActionPreference = "Stop"

$jdkCandidates = @(
    "$env:USERPROFILE\.jdks\ms-21.0.10",
    "$env:USERPROFILE\.jdks\temurin-21*",
    "C:\Program Files\Eclipse Adoptium\jdk-21*",
    "C:\Program Files\Java\jdk-21*"
)

$javaHome = $null
foreach ($pattern in $jdkCandidates) {
    $match = Get-Item $pattern -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($match -and (Test-Path (Join-Path $match.FullName "bin\java.exe"))) {
        $javaHome = $match.FullName
        break
    }
}

if (-not $javaHome) {
    throw "JDK 21 not found. Install Temurin/Microsoft JDK 21 and re-run."
}

$env:JAVA_HOME = $javaHome
$env:Path = "$javaHome\bin;$env:Path"

$mvn = Get-Command mvn -ErrorAction SilentlyContinue
if (-not $mvn) {
    $fallback = Join-Path $env:TEMP "apache-maven-3.9.6\bin\mvn.cmd"
    if (-not (Test-Path $fallback)) {
        throw "Maven not found on PATH and fallback $fallback missing."
    }
    $mvnCmd = $fallback
} else {
    $mvnCmd = $mvn.Source
}

Write-Host "JAVA_HOME=$env:JAVA_HOME"
& $mvnCmd @args
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
