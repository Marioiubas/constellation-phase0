#Requires -Version 7.4
<#
  Constellation Phase 0 - Windows Release bench acceptance, executed fail-closed.
  Record: docs/phase0/source-freeze-round8-v3.yaml (script revision 3).
  INTEGRITY GATE, before any build or capture: (1) the record's SHA-256 must equal
  -ExpectedRecordSha256, copied by the operator from the approved ruling (never
  computed from the local file); (2) this script's SHA-256 must equal the record's
  protocol_script.sha256; (3) the record's frozen_files must equal the frozen set
  compiled in below. This stops accidental drift (wrong revision, CRLF rewrite,
  partial edit). A deliberately altered script could delete its own check; review
  catches that (bundled script digest vs the independently held pin).
  SHELL CONTRACT: PowerShell 7.4+ Core inside the VS 2022 x64 developer environment
  (Enter-VsDevShell -Arch amd64 -HostArch amd64); never Windows PowerShell 5.1 or cmd.exe. Files are
  written UTF-8 without BOM via .NET, never '>' (UTF-16LE in 5.1) or Out-File (BOM).
  Every evidence field is produced here; every native exit code is checked at once;
  any unexpected result ABORTS with its reason recorded. No frozen file is modified.
  USAGE: pwsh -NoProfile -ExecutionPolicy Bypass -File tools\probe\bench_acceptance.ps1
           -Bench LAB-A -Session S2026-09-XX-A -ExpectedRecordSha256 <digest from the ruling>
  Transfer script, record and frozen files byte-exact (LF, no BOM, no autocrlf).
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidateSet('LAB-A', 'LAB-B')][string]$Bench,
    [Parameter(Mandatory)][ValidatePattern('^(?!SELFHASH)[A-Za-z0-9._-]{4,64}$')][string]$Session,
    [Parameter(Mandatory)][ValidatePattern('^[0-9A-Fa-f]{64}$')][string]$ExpectedRecordSha256,
    [string]$RecordPath = 'docs\phase0\source-freeze-round8-v3.yaml',
    [string]$RepoRoot = (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)),
    [string]$Python = 'python'
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false   # $LASTEXITCODE is gated explicitly
$Utf8NoBom = [System.Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = $Utf8NoBom
$OutputEncoding = $Utf8NoBom
$env:PYTHONUTF8 = '1'                   # CPython writes cp1252 to pipes otherwise
$env:PYTHONIOENCODING = 'utf-8'

# ---------------------------------------------------------------- frozen set
$FrozenFiles = [ordered]@{
    'tools/observed_manifest.py'          = 'f421928e5e14dd7934956391b7a3af6cca2880a61b52b39d8db7c4bd1ed01f5b'
    'tests/test_observed_manifest.py'     = '29755aa4330f28772f6ee6baee2aae20495b16ffc1a429fcdce25371ad393bd1'
    'tests/raw_json_sweep.py'             = '66ad405da01b52fe29e4c619ff1e3d7749888b027b8b528a42d432f10c5e3fde'
    'tools/probe/constellation_probe.cpp' = '6b748b70eba244874e835322238dec88a7cef932fda644e9efe9b082b4c1f002'
    'tools/probe/CMakeLists.txt'          = 'bba70ac10605f4f75b796c9b091ddd0e31332638d00f8122405596cfca29534d'
    'tools/probe/README.md'               = '2389b96cba1b6d4199352c8389ff433cf416021943d8b2c2559b242da8f60235'
}
$ProbeVersionPin = 'constellation-probe/1.2.0'

# ------------------------------------------------------------------ helpers
$Evidence = [ordered]@{
    schema      = 'constellation.phase0.bench-evidence/2'
    status      = 'IN_PROGRESS'
    bench       = $Bench
    session_id  = $Session
    started_utc = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ', [cultureinfo]::InvariantCulture)
    steps       = [ordered]@{}
}
$script:EvidencePath = $null
$script:RecordLines = @()
$script:Nsm = $null

function Utc { (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ', [cultureinfo]::InvariantCulture) }
function Full([string]$p) { [System.IO.Path]::GetFullPath($p, (Get-Location).Path) }
function Write-Utf8NoBom([string]$Path, [string]$Text) { [System.IO.File]::WriteAllText((Full $Path), $Text, $Utf8NoBom) }
function Sha256([string]$Path) { (Get-FileHash -Algorithm SHA256 -LiteralPath (Full $Path)).Hash.ToLowerInvariant() }

function Has-Bom([string]$Path) {
    $b = [System.IO.File]::ReadAllBytes((Full $Path))
    return ($b.Length -ge 3 -and $b[0] -eq 0xEF -and $b[1] -eq 0xBB -and $b[2] -eq 0xBF) }

function Remove-IfExists([string]$Path) { if (Test-Path -LiteralPath $Path) { Remove-Item -LiteralPath $Path -Force -Recurse } }

function Save-Evidence {
    # Before the bundle exists (step 0), evidence goes to a fixed preflight
    # file in the working directory so an abort is never console-only.
    $target = if ($null -ne $script:EvidencePath) { $script:EvidencePath }
              else { "bench_evidence_preflight_${Bench}_${Session}.json" }
    Write-Utf8NoBom $target (($Evidence | ConvertTo-Json -Depth 12) + "`n")
}

function Abort([string]$Reason) {
    $Evidence['status'] = 'ABORTED'
    $Evidence['abort_reason'] = $Reason
    $Evidence['aborted_utc'] = Utc
    Save-Evidence
    Write-Host "ABORT: $Reason" -ForegroundColor Red
    exit 1
}

function Step([string]$Name) {
    $Evidence['steps'][$Name] = [ordered]@{ started_utc = (Utc) }
    Write-Host "== $Name ==" -ForegroundColor Cyan
    return $Evidence['steps'][$Name]
}

# Run a native command, capture combined output, check the exit code NOW.
function Invoke-Native {
    param(
        [Parameter(Mandatory)][string]$Label,
        [Parameter(Mandatory)][string]$Exe,
        [string[]]$Arguments = @(),
        [int[]]$ExpectExit = @(0)
    )
    $ErrorActionPreference = 'Continue'      # stderr lines must not throw
    $lines = @()
    try {
        $lines = @(& $Exe @Arguments 2>&1 | ForEach-Object { "$_" })
    } catch {
        Abort "$Label`: could not run '$Exe' ($($_.Exception.Message))"
    }
    $code = $LASTEXITCODE
    if ($null -eq $code) { Abort "$Label`: no exit code observed for '$Exe'" }
    if ($code -notin $ExpectExit) {
        Abort ("{0}: exit {1}, expected {2}. Output tail: {3}" -f $Label, $code,
            ($ExpectExit -join '|'), (($lines | Select-Object -Last 5) -join ' / '))
    }
    return [pscustomobject]@{ Exit = $code; Lines = $lines }
}

function Read-JsonFile([string]$Path) {
    # -AsHashtable: a missing key reads as $null under strict mode. Duplicate-key
    # rejection is NOT relied on here: every file parsed by this script comes from
    # the frozen probe/validator, whose strict loader is the real gate.
    Get-Content -LiteralPath (Full $Path) -Raw -Encoding utf8 | ConvertFrom-Json -AsHashtable -Depth 64
}

# Lines of one top-level block of the protocol record (the record and this
# script are revised together; a column-0 line ends the block).
function Get-TopBlock([string]$Key) {
    $in = $false
    foreach ($l in $script:RecordLines) {
        if ($in) { if ($l -match '^\S') { return }; $l }
        elseif ($l -match ('^' + $Key + ':\s*(#.*)?$')) { $in = $true }
    }
}

function Get-CacheVar([string]$Text, [string]$Name) {
    $m = [regex]::Match($Text, '(?m)^' + [regex]::Escape($Name) + ':[A-Z]+=(.*?)\r?$')
    if ($m.Success) { return $m.Groups[1].Value } else { return $null } }

function Get-CmakeSet([string]$Text, [string]$Name) {
    $m = [regex]::Match($Text, 'set\(' + [regex]::Escape($Name) + ' "([^"]*)"\)')
    if ($m.Success) { return $m.Groups[1].Value } else { return $null } }

function Get-NodeText($Node, [string]$Child) {
    $n = $Node.SelectSingleNode("m:$Child", $script:Nsm)
    if ($null -eq $n) { return $null } else { return $n.InnerText.Trim() } }

# Any terminating error not routed through Abort still records its reason.
trap {
    $where = if ($_.InvocationInfo) { " (line $($_.InvocationInfo.ScriptLineNumber))" } else { '' }
    Abort ("unhandled: " + $_.Exception.Message + $where)
}

function Assert-NoPassLine([string]$Label, [string[]]$Lines) {
    $n = @($Lines | Where-Object { $_ -cmatch '\bPASS\b' }).Count
    if ($n -ne 0) { Abort "$Label`: $n line(s) containing PASS (must be 0)" }
    return $n
}

# ---------------------------------------------- step 0: integrity gate FIRST
Set-Location -LiteralPath $RepoRoot
$env0 = Step 'step0_integrity_environment_and_frozen_sources'
$env0['script_path']            = $PSCommandPath
$env0['script_sha256']          = Sha256 $PSCommandPath
$env0['record_path']            = $RecordPath
$env0['record_sha256_expected'] = $ExpectedRecordSha256.ToLowerInvariant()
if (-not (Test-Path -LiteralPath $RecordPath -PathType Leaf)) { Abort "protocol record not found at $RecordPath" }
$env0['record_sha256']          = Sha256 $RecordPath
if ($env0['record_sha256'] -ne $env0['record_sha256_expected']) {
    Abort "protocol record digest $($env0['record_sha256']) != the approved digest supplied with -ExpectedRecordSha256" }
$script:RecordLines = [System.IO.File]::ReadAllLines((Full $RecordPath))
foreach ($key in 'protocol_script', 'frozen_files') {
    $n = @($script:RecordLines | Where-Object { $_ -match ('^' + $key + ':') }).Count
    if ($n -ne 1) { Abort "record carries $n top-level '$key' blocks (exactly 1 required)" }
}
$pins = @(Get-TopBlock 'protocol_script' | Where-Object { $_ -match '^\s+sha256:\s*[0-9a-f]{64}\s*(#.*)?$' } |
          ForEach-Object { $_ -replace '^\s+sha256:\s*([0-9a-f]{64}).*$', '$1' })
if ($pins.Count -ne 1) { Abort "record carries $($pins.Count) protocol_script.sha256 values (exactly 1 required)" }
$env0['script_sha256_pinned'] = $pins[0]
if ($env0['script_sha256'] -ne $pins[0]) {
    Abort "script digest $($env0['script_sha256']) != record protocol_script.sha256 $($pins[0]); refusing to run an unpinned script" }
$recFrozen = [ordered]@{}
foreach ($l in @(Get-TopBlock 'frozen_files')) {
    if ($l -match '^\s+([^\s:]+):\s+([0-9a-f]{64})\s*(#.*)?$') { $recFrozen[$Matches[1]] = $Matches[2] }
}
$agree = ($recFrozen.Count -eq $FrozenFiles.Count)
foreach ($k in $FrozenFiles.Keys) { if (-not $recFrozen.Contains($k) -or $recFrozen[$k] -ne $FrozenFiles[$k]) { $agree = $false } }
$env0['record_frozen_set_matches_script'] = $agree
if (-not $agree) { Abort 'record frozen_files differ from the frozen set compiled into this script' }

# ---- shell contract: PowerShell 7.4 Core inside a VS 2022 x64 developer env
$psv = $PSVersionTable.PSVersion
if ($PSVersionTable.PSEdition -ne 'Core' -or $psv -lt [version]'7.4') {
    Abort "shell contract: PowerShell 7.4+ (Core) required, found $($PSVersionTable.PSEdition) $psv"
}
if ([string]$env:VSCMD_VER -notmatch '^17\.') { Abort "shell contract: VS 2022 developer environment required (VSCMD_VER '$($env:VSCMD_VER)', 17.x expected)" }
if ($env:VisualStudioVersion -ne '17.0')      { Abort "shell contract: VisualStudioVersion '$($env:VisualStudioVersion)', 17.0 (VS 2022) expected" }
if ($env:VSCMD_ARG_TGT_ARCH -ne 'x64')        { Abort "shell contract: target arch '$($env:VSCMD_ARG_TGT_ARCH)', x64 required" }
if ([string]$env:VCToolsVersion -notmatch '^14\.[34]\d\.') { Abort "shell contract: VCToolsVersion '$($env:VCToolsVersion)' is not a VS 2022 v143 toolset (14.3x/14.4x)" }
foreach ($tool in 'cl.exe', 'cmake.exe', $Python) {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) { Abort "shell contract: '$tool' not on PATH" }
}
$os = Get-ItemProperty -LiteralPath 'HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion'
$env0['powershell']            = "$($PSVersionTable.PSEdition) $psv"
$env0['vscmd_ver']             = $env:VSCMD_VER
$env0['visual_studio_version'] = $env:VisualStudioVersion
$env0['vctools_version']       = $env:VCToolsVersion
$env0['target_arch']           = $env:VSCMD_ARG_TGT_ARCH
$env0['os_product']            = $os.ProductName
$env0['os_product_note']       = 'registry ProductName reads "Windows 10 Pro" on Windows 11; edition is validated from operator.json, build/UBR below are authoritative'
$env0['os_build']              = "$($os.CurrentBuild).$($os.UBR)"
$env0['os_display']            = $os.DisplayVersion
$env0['python_version']        = (Invoke-Native 'python --version' $Python @('--version')).Lines -join ' '
$env0['cmake_version']         = (Invoke-Native 'cmake --version' 'cmake.exe' @('--version')).Lines[0]

$digests = [ordered]@{}
$allMatch = $true
foreach ($rel in $FrozenFiles.Keys) {
    $p = $rel -replace '/', [System.IO.Path]::DirectorySeparatorChar
    if (-not (Test-Path -LiteralPath $p)) { $digests[$rel] = 'MISSING'; $allMatch = $false; continue }
    $h = Sha256 $p
    $digests[$rel] = $h
    if ($h -ne $FrozenFiles[$rel]) { $allMatch = $false }
}
$env0['observed_digests'] = $digests
$env0['all_match'] = $allMatch
if (-not $allMatch) { Abort 'frozen-source digests do not match source-freeze-round8: the freeze is void' }

# Evidence lives in the (fresh) bundle directory from here on.
$BundleDir = "bundle_${Bench}_${Session}"
if (Test-Path -LiteralPath $BundleDir) { Abort "bundle directory '$BundleDir' already exists (stale evidence)" }
New-Item -ItemType Directory -Path $BundleDir | Out-Null
$script:EvidencePath = Join-Path $BundleDir 'bench_evidence.json'
Save-Evidence

# ------------------------------------------------------------------ step 1
$s1 = Step 'step1_build'
Remove-IfExists 'build'
$cfg = Invoke-Native 'cmake configure' 'cmake.exe' @('-B', 'build', '-S', 'tools\probe', '-G', 'Visual Studio 17 2022', '-A', 'x64')
$bld = Invoke-Native 'cmake build' 'cmake.exe' @('--build', 'build', '--config', 'Release')
$buildLog = Join-Path $BundleDir 'build.log'
Write-Utf8NoBom $buildLog (((@('## cmake configure') + $cfg.Lines + @('## cmake build') + $bld.Lines) -join "`n") + "`n")
$s1['configure_exit_code'] = $cfg.Exit
$s1['build_exit_code']     = $bld.Exit
$s1['warning_count']       = @($bld.Lines | Where-Object { $_ -cmatch 'warning C\d{4}' }).Count
$s1['warning_count_note']  = 'raw log lines matching "warning C####" (MSBuild repeats warnings in its summary; not a distinct count)'
$s1['error_count']         = @($bld.Lines | Where-Object { $_ -cmatch 'error (C|LNK|MSB)\d{4}' }).Count
$s1['build_log_sha256']    = Sha256 $buildLog
if ($s1['error_count'] -ne 0) { Abort "build reported $($s1['error_count']) error line(s)" }
# ---- compiler evidence is read from what CMake/MSBuild actually used, not PATH
$CacheFile = 'build\CMakeCache.txt'
$cache = Get-Content -LiteralPath $CacheFile -Raw
$s1['cmake_generator']          = Get-CacheVar $cache 'CMAKE_GENERATOR'
$s1['cmake_generator_platform'] = Get-CacheVar $cache 'CMAKE_GENERATOR_PLATFORM'
$s1['cmake_generator_instance'] = Get-CacheVar $cache 'CMAKE_GENERATOR_INSTANCE'
if ($s1['cmake_generator'] -ne 'Visual Studio 17 2022') { Abort "CMake generator '$($s1['cmake_generator'])', 'Visual Studio 17 2022' required" }
if ($s1['cmake_generator_platform'] -ne 'x64')          { Abort "CMake generator platform '$($s1['cmake_generator_platform'])', x64 required" }
$ccFiles = @(Get-ChildItem -LiteralPath 'build\CMakeFiles' -Filter 'CMakeCXXCompiler.cmake' -Recurse -File)
if ($ccFiles.Count -ne 1) { Abort "expected exactly one CMakeCXXCompiler.cmake under build\CMakeFiles, found $($ccFiles.Count)" }
$CxxCompilerFile = $ccFiles[0].FullName
$cc = Get-Content -LiteralPath $CxxCompilerFile -Raw
$BuildCl = Get-CmakeSet $cc 'CMAKE_CXX_COMPILER'
$s1['build_compiler_path']    = $BuildCl
$s1['build_compiler_id']      = Get-CmakeSet $cc 'CMAKE_CXX_COMPILER_ID'
$s1['build_compiler_version'] = Get-CmakeSet $cc 'CMAKE_CXX_COMPILER_VERSION'
if ($s1['build_compiler_id'] -ne 'MSVC') { Abort "build compiler id '$($s1['build_compiler_id'])', MSVC required" }
if ([string]$s1['build_compiler_version'] -notmatch '^19\.[34]\d\.') {
    Abort "build compiler version '$($s1['build_compiler_version'])' is not VS 2022 MSVC (19.3x/19.4x)" }
if (-not $BuildCl -or -not (Test-Path -LiteralPath $BuildCl -PathType Leaf)) { Abort "build compiler '$BuildCl' not found" }
$ErrorActionPreference = 'Continue'; $bclBanner = @(& $BuildCl 2>&1 | ForEach-Object { "$_" } | Where-Object { $_ -match 'Version\s+\d+\.\d+' }); $ErrorActionPreference = 'Stop'
$s1['build_compiler_banner']     = if ($bclBanner.Count -gt 0) { $bclBanner[0].Trim() } else { 'banner not matched (non-English locale?)' }
$s1['path_cl']                   = (Get-Command cl.exe).Source
$s1['path_cl_is_build_compiler'] = [string]::Equals((Full $s1['path_cl']), (Full $BuildCl), [System.StringComparison]::OrdinalIgnoreCase)
# ---- Release|x64 settings from the generated project (XML, not substring match)
$VcxFile = 'build\constellation_probe.vcxproj'
$doc = [System.Xml.XmlDocument]::new()
$doc.Load((Full $VcxFile))
$script:Nsm = [System.Xml.XmlNamespaceManager]::new($doc.NameTable)
$script:Nsm.AddNamespace('m', 'http://schemas.microsoft.com/developer/msbuild/2003')
$clNodes  = $doc.SelectNodes("//m:ItemDefinitionGroup[contains(@Condition,'Release|x64')]/m:ClCompile", $script:Nsm)
$cfgNodes = $doc.SelectNodes("//m:PropertyGroup[contains(@Condition,'Release|x64') and @Label='Configuration']", $script:Nsm)
if ($clNodes.Count -ne 1 -or $cfgNodes.Count -ne 1) {
    Abort "vcxproj: expected one Release|x64 ClCompile and Configuration group, found $($clNodes.Count)/$($cfgNodes.Count)" }
$relCl = $clNodes.Item(0); $relCfg = $cfgNodes.Item(0)
$addl = [string](Get-NodeText $relCl 'AdditionalOptions')
$s1['release_platform_toolset']   = Get-NodeText $relCfg 'PlatformToolset'
$s1['release_warning_level']      = Get-NodeText $relCl 'WarningLevel'
$s1['release_conformance_mode']   = Get-NodeText $relCl 'ConformanceMode'
$s1['release_runtime_library']    = Get-NodeText $relCl 'RuntimeLibrary'
$s1['release_additional_options'] = $addl
$s1['flag_w4']               = ($s1['release_warning_level'] -eq 'Level4') -or ($addl -match '(^|\s)/W4(\s|$)')
$s1['flag_permissive_minus'] = ($s1['release_conformance_mode'] -eq 'true') -or ($addl -match '(^|\s)/permissive-(\s|$)')
$s1['static_crt_release']    = ($s1['release_runtime_library'] -eq 'MultiThreaded')
if ($s1['release_platform_toolset'] -ne 'v143') { Abort "vcxproj Release|x64 PlatformToolset '$($s1['release_platform_toolset'])', v143 (VS 2022) required" }
if (-not $s1['flag_w4'])               { Abort 'vcxproj Release|x64 does not carry /W4' }
if (-not $s1['flag_permissive_minus']) { Abort 'vcxproj Release|x64 does not carry /permissive-' }
if (-not $s1['static_crt_release'])    { Abort "vcxproj Release|x64 RuntimeLibrary '$($s1['release_runtime_library'])', MultiThreaded (static CRT) required" }
$s1['cmake_cache_sha256']        = Sha256 $CacheFile
$s1['cxx_compiler_cmake_sha256'] = Sha256 $CxxCompilerFile
$s1['vcxproj_sha256']            = Sha256 $VcxFile
$Exe = 'build\Release\constellation_probe.exe'
if (-not (Test-Path -LiteralPath $Exe)) { Abort "built executable not found at $Exe" }
Save-Evidence

# ------------------------------------------------------------------ step 2
$s2 = Step 'step2_hash_executable'
$ExeHash = Sha256 $Exe
$s2['exe_sha256'] = $ExeHash
$s2['exe_bytes']  = (Get-Item -LiteralPath $Exe).Length
Save-Evidence

# ------------------------------------------------------------------ step 3
$s3 = Step 'step3_embedded_self_hash'
$SelfHashFile = 'selfhash_check.json'          # distinct from the acceptance captures
Remove-IfExists $SelfHashFile
$r3 = Invoke-Native 'self-hash capture' $Exe @('--json', $SelfHashFile, '--session', "SELFHASH-$(Utc)", '--condition', 'idle')
if (-not (Test-Path -LiteralPath $SelfHashFile)) { Abort 'self-hash capture produced no file' }
$sh = Read-JsonFile $SelfHashFile
$s3['capture_exit_code']    = $r3.Exit
$s3['embedded_sha256']      = [string]$sh['probe_binary_sha256']
$s3['probe_version']        = [string]$sh['probe_version']
$s3['matches_step2']        = ($s3['embedded_sha256'] -eq $ExeHash)
$s3['selfhash_file_sha256'] = Sha256 $SelfHashFile
if (-not $s3['matches_step2'])                 { Abort "embedded self-hash $($s3['embedded_sha256']) != Get-FileHash $ExeHash" }
if ($s3['probe_version'] -ne $ProbeVersionPin) { Abort "probe_version '$($s3['probe_version'])' != pin '$ProbeVersionPin'" }
Save-Evidence

# ------------------------------------------------------------------ step 4
$s4 = Step 'step4_negative_cli_checks'
# (a) --json without --session/--condition: exit 2, no file created
Remove-IfExists 'neg_nosession.json'
$a = Invoke-Native 'neg: json without session' $Exe @('--json', 'neg_nosession.json') -ExpectExit 2
$s4['json_without_session'] = [ordered]@{ observed_exit = $a.Exit; expected_exit = 2
    output_file_created = (Test-Path -LiteralPath 'neg_nosession.json') }
if ($s4['json_without_session']['output_file_created']) { Abort 'neg: --json without session created an output file' }
# (b) deterministic unwritable target: an existing DIRECTORY as the output file
$negDir = 'neg_unwritable.dir'
Remove-IfExists $negDir
New-Item -ItemType Directory -Path $negDir | Out-Null
$before = @(Get-ChildItem -LiteralPath '.' -Force | ForEach-Object { $_.Name } | Sort-Object)
$b = Invoke-Native 'neg: json to directory' $Exe @('--json', $negDir, '--session', 'T', '--condition', 'idle') -ExpectExit 4
$after = @(Get-ChildItem -LiteralPath '.' -Force | ForEach-Object { $_.Name } | Sort-Object)
$s4['json_to_directory'] = [ordered]@{ observed_exit = $b.Exit; expected_exit = 4
    target_still_directory = (Test-Path -LiteralPath $negDir -PathType Container)
    new_entries_in_cwd = @(Compare-Object $before $after | ForEach-Object { $_.InputObject })
    entries_inside_target = @(Get-ChildItem -LiteralPath $negDir -Force).Count }
if (-not $s4['json_to_directory']['target_still_directory']) { Abort 'neg: unwritable target is no longer a directory' }
if ($s4['json_to_directory']['new_entries_in_cwd'].Count -ne 0 -or $s4['json_to_directory']['entries_inside_target'] -ne 0) {
    Abort 'neg: --json to a directory created an output entry' }
Remove-IfExists $negDir
# (c)/(d) in-binary drift flags fail closed and never print PASS
$c = Invoke-Native 'neg: --drift-topology' $Exe @('--drift-topology', $SelfHashFile) -ExpectExit 2
$s4['drift_topology_flag'] = [ordered]@{ observed_exit = $c.Exit; expected_exit = 2
    pass_lines = (Assert-NoPassLine 'neg: --drift-topology' $c.Lines) }
$d = Invoke-Native 'neg: --verify' $Exe @('--verify', $SelfHashFile) -ExpectExit 2
$s4['verify_alias'] = [ordered]@{ observed_exit = $d.Exit; expected_exit = 2
    pass_lines = (Assert-NoPassLine 'neg: --verify' $d.Lines) }
$s4['not_testable_on_populated_bench'] = @('zero_adapter_enumeration_exit_3', 'hostname_failure_exit_5')
Save-Evidence

# ------------------------------------------------------------------ step 5
$s5 = Step 'step5_capture_session_bound_pair'
$IdleFile = 'probe_idle.json'; $LoadFile = 'probe_load.json'
Remove-IfExists $IdleFile; Remove-IfExists $LoadFile
$ri = Invoke-Native 'idle capture' $Exe @('--json', $IdleFile, '--session', $Session, '--condition', 'idle')
if (-not (Test-Path -LiteralPath $IdleFile)) { Abort 'idle capture produced no file' }
$s5['idle_capture_exit_code'] = $ri.Exit
$s5['workload_prompt_utc'] = Utc
Read-Host 'Start the sanity workload (spinning-cube + copy loop), let it settle, then press Enter' | Out-Null
$s5['workload_confirmed_utc'] = Utc
$rl = Invoke-Native 'load capture' $Exe @('--json', $LoadFile, '--session', $Session, '--condition', 'load')
if (-not (Test-Path -LiteralPath $LoadFile)) { Abort 'load capture produced no file' }
$s5['load_capture_exit_code'] = $rl.Exit
$ji = Read-JsonFile $IdleFile; $jl = Read-JsonFile $LoadFile
$s5['probe_idle_sha256'] = Sha256 $IdleFile
$s5['probe_load_sha256'] = Sha256 $LoadFile
$s5['idle_captured_utc'] = [string]$ji['session']['captured_utc']
$s5['load_captured_utc'] = [string]$jl['session']['captured_utc']
$s5['host_name']         = [string]$ji['session']['host_name']
$s5['same_session_and_host'] = (($ji['session']['session_id'] -eq $Session) -and ($jl['session']['session_id'] -eq $Session) -and
                               ($ji['session']['host_name'] -eq $jl['session']['host_name']))
$s5['embedded_hash_both_match_exe'] = (($ji['probe_binary_sha256'] -eq $ExeHash) -and ($jl['probe_binary_sha256'] -eq $ExeHash))
if (-not $s5['same_session_and_host'])        { Abort 'captures disagree on session_id/host_name' }
if (-not $s5['embedded_hash_both_match_exe']) { Abort 'a capture embeds a self-hash different from the built executable' }
Save-Evidence

# ------------------------------------------------------------------ step 6
$s6 = Step 'step6_validate_with_external_hash'
$OpFile = 'operator.json'
if (Test-Path -LiteralPath $OpFile) {
    # No session field in the operator contract: an earlier session's file would carry
    # its sanity verdicts unchanged. Set it aside (never bundled); start from a fresh template.
    $prev = "$OpFile.PREVIOUS-$((Utc) -replace '[:]', '')"
    $s6['operator_previous_file'] = $prev
    $s6['operator_previous_sha256'] = Sha256 $OpFile
    Move-Item -LiteralPath $OpFile -Destination $prev -Force
}
$tpl = Invoke-Native 'emit operator template' $Python @('tools\observed_manifest.py', '--emit-operator-template', $Bench)
Write-Utf8NoBom $OpFile (($tpl.Lines -join "`n") + "`n")
$s6['operator_template_written_utc'] = Utc
$s6['operator_template_sha256'] = Sha256 $OpFile
Read-Host "Fill EVERY field of $OpFile (save as UTF-8 WITHOUT BOM), then press Enter" | Out-Null
$s6['operator_filled_utc'] = Utc
if (Has-Bom $OpFile) { Abort "$OpFile carries a UTF-8 BOM (Windows PowerShell '>' / Out-File artifact); re-save without BOM" }
$s6['operator_json_sha256'] = Sha256 $OpFile
if ($s6['operator_json_sha256'] -eq $s6['operator_template_sha256']) { Abort "$OpFile is still the unfilled template" }
$Manifest = "observed_${Bench}.json"; $Sidecar = "$Manifest.sha256"
Remove-IfExists $Manifest; Remove-IfExists $Sidecar
$ErrorActionPreference = 'Continue'
$vLines = @(& $Python 'tools\observed_manifest.py' '--bench' $Bench '--probe-idle' $IdleFile '--probe-load' $LoadFile `
             '--operator' $OpFile '--expected-probe-sha256' $ExeHash '--out' $Manifest 2>&1 | ForEach-Object { "$_" })
$vExit = $LASTEXITCODE                       # captured IMMEDIATELY, gated before --check
$ErrorActionPreference = 'Stop'
Write-Utf8NoBom (Join-Path $BundleDir 'validator_output.txt') (($vLines -join "`n") + "`n")
$s6['validator_exit_code'] = $vExit
$s6['validator_output_sha256'] = Sha256 (Join-Path $BundleDir 'validator_output.txt')
if ($vExit -ne 0) {
    # A FAIL manifest is still written by the (frozen) validator: quarantine it
    # so it can never be submitted, and never run --check on it.
    $stamp = (Utc) -replace '[:]', ''
    foreach ($f in $Manifest, $Sidecar) {
        if (Test-Path -LiteralPath $f) { Move-Item -LiteralPath $f -Destination "$f.FAILED-$stamp" -Force } }
    $s6['quarantined'] = $true
    Abort "validator exit $vExit (mechanical validation not PASS); --check NOT run; outputs quarantined as *.FAILED-$stamp"
}
if (-not (Test-Path -LiteralPath $Manifest) -or -not (Test-Path -LiteralPath $Sidecar)) { Abort 'validator exit 0 but manifest/sidecar missing' }
$chk = Invoke-Native '--check' $Python @('tools\observed_manifest.py', '--check', $Manifest)
$s6['check_exit_code'] = $chk.Exit
$m = Read-JsonFile $Manifest
$s6['mechanical_validation']    = [string]$m['mechanical_validation']
$s6['manifest_expected_sha']    = [string]$m['expected_probe_sha256']
$s6['checks_total']             = @($m['report']).Count
$s6['checks_failed']            = @($m['report'] | Where-Object { $_['verdict'] -eq 'FAIL' }).Count
$s6['observed_manifest_sha256'] = Sha256 $Manifest
$s6['sidecar_sha256_value']     = ((Get-Content -LiteralPath $Sidecar -Raw) -split '\s+')[0]
$s6['sidecar_file_sha256']      = Sha256 $Sidecar
if ($s6['mechanical_validation'] -ne 'PASS')   { Abort "manifest says mechanical_validation=$($s6['mechanical_validation'])" }
if ($s6['checks_failed'] -ne 0)                { Abort "manifest report carries $($s6['checks_failed']) FAIL row(s)" }
if ($s6['manifest_expected_sha'] -ne $ExeHash) { Abort 'manifest expected_probe_sha256 != built executable hash' }
if ($s6['sidecar_sha256_value'] -ne $s6['observed_manifest_sha256']) { Abort 'detached sidecar does not match manifest bytes' }
Save-Evidence

# ------------------------------------------------------------------ step 7
$s7 = Step 'step7_bundle_for_independent_review'
# Each bundled file is re-hashed against its recorded digest; frozen build inputs go under sources/.
$items = @(
    @{ src = $Exe;             dst = 'constellation_probe.exe';     expect = $ExeHash },
    @{ src = $CacheFile;       dst = 'CMakeCache.txt';              expect = $s1['cmake_cache_sha256'] },
    @{ src = $CxxCompilerFile; dst = 'CMakeCXXCompiler.cmake';      expect = $s1['cxx_compiler_cmake_sha256'] },
    @{ src = $VcxFile;         dst = 'constellation_probe.vcxproj'; expect = $s1['vcxproj_sha256'] },
    @{ src = $SelfHashFile;    dst = $SelfHashFile;                 expect = $s3['selfhash_file_sha256'] },
    @{ src = $IdleFile;        dst = $IdleFile;                     expect = $s5['probe_idle_sha256'] },
    @{ src = $LoadFile;        dst = $LoadFile;                     expect = $s5['probe_load_sha256'] },
    @{ src = $OpFile;          dst = $OpFile;                       expect = $s6['operator_json_sha256'] },
    @{ src = $Manifest;        dst = $Manifest;                     expect = $s6['observed_manifest_sha256'] },
    @{ src = $Sidecar;         dst = $Sidecar;                      expect = $s6['sidecar_file_sha256'] },
    @{ src = $PSCommandPath;   dst = 'bench_acceptance.ps1';        expect = $env0['script_sha256'] },
    @{ src = $RecordPath;      dst = (Split-Path -Leaf $RecordPath); expect = $env0['record_sha256'] }
) + @($FrozenFiles.Keys | ForEach-Object { @{ src = ($_ -replace '/', '\'); dst = "sources/$_"; expect = $FrozenFiles[$_] } })
foreach ($it in $items) {
    if (-not (Test-Path -LiteralPath $it.src)) { Abort "bundle: missing $($it.src)" }
    $dst = Join-Path $BundleDir $it.dst
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $dst) | Out-Null
    Copy-Item -LiteralPath $it.src -Destination $dst -Force
    if ((Sha256 $dst) -ne $it.expect) { Abort "bundle: $($it.dst) differs from the recorded bytes" }
}
$tool = @("utc: $(Utc)", "bench: $Bench", "session: $Session", "exe_sha256: $ExeHash",
    "record: $($env0['record_path']) sha256 $($env0['record_sha256'])", "script_sha256: $($env0['script_sha256'])",
    "powershell: $($env0['powershell'])", "vscmd_ver: $($env0['vscmd_ver'])", "visual_studio_version: $($env0['visual_studio_version'])",
    "vctools_version: $($env0['vctools_version'])", "target_arch: $($env0['target_arch'])", "cmake: $($env0['cmake_version'])",
    "cmake_generator: $($s1['cmake_generator']) / $($s1['cmake_generator_platform']) / $($s1['cmake_generator_instance'])",
    "platform_toolset: $($s1['release_platform_toolset'])", "build_compiler_banner: $($s1['build_compiler_banner'])",
    "build_compiler: $($s1['build_compiler_id']) $($s1['build_compiler_version']) at $($s1['build_compiler_path'])",
    "python: $($env0['python_version'])", "os: $($env0['os_product']) $($env0['os_display']) build $($env0['os_build'])")
Write-Utf8NoBom (Join-Path $BundleDir 'toolchain.txt') (($tool -join "`n") + "`n")
$Evidence['status'] = 'COMPLETE_PENDING_INDEPENDENT_REVIEW'
$Evidence['completed_utc'] = Utc
$s7['bundle_dir'] = (Full $BundleDir)
Save-Evidence
# Inventory: every bundle file, recursive, relative '/' paths, shasum -c format (not itself/seal).
$bundleFull = Full $BundleDir
$inv = @(Get-ChildItem -LiteralPath $BundleDir -File -Recurse |
    ForEach-Object { [pscustomobject]@{ Rel = ([System.IO.Path]::GetRelativePath($bundleFull, $_.FullName) -replace '\\', '/'); Path = $_.FullName } } |
    Where-Object { $_.Rel -notin 'bundle_inventory.sha256', 'bundle_seal.txt' } |
    Sort-Object Rel |
    ForEach-Object { '{0}  {1}' -f (Sha256 $_.Path), $_.Rel })
Write-Utf8NoBom (Join-Path $BundleDir 'bundle_inventory.sha256') (($inv -join "`n") + "`n")
# Seal written LAST: COMPLETE evidence without a matching seal means the run did not finish.
$invHash = Sha256 (Join-Path $BundleDir 'bundle_inventory.sha256')
Write-Utf8NoBom (Join-Path $BundleDir 'bundle_seal.txt') ("COMPLETE_PENDING_INDEPENDENT_REVIEW`ninventory_sha256: $invHash`nsealed_utc: $(Utc)`n")
Write-Host ''
Write-Host "COMPLETE - bundle at $BundleDir ($($inv.Count) files inventoried)." -ForegroundColor Green
Write-Host 'Status: COMPLETE_PENDING_INDEPENDENT_REVIEW. No TOPOLOGY_ACCEPTED_G1_READY or G1 credit is granted by this script.'
exit 0
