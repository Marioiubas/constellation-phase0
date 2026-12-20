<#
Constellation compute track (X3-X5 prerequisite): READ-ONLY hardware and clock fingerprint
of the Windows PC, before any benchmark.

This script only QUERIES. It does not install, update or configure drivers, firmware,
BIOS, power plans, clocks, overclocks or fan curves, and it needs no administrator rights.
It is separate from the frozen Phase 0 topology probe (tools/probe), which belongs to
the graphics track.

Usage (PowerShell, from the repository root):
  powershell -ExecutionPolicy Bypass -File scripts\vector\windows_fingerprint.ps1 -Out fingerprint_idle.json
  # PCIe link generation drops at idle. To record it UNDER LOAD, start a GPU load
  # (for example the X3 CUDA hardware test) and run in parallel:
  powershell -ExecutionPolicy Bypass -File scripts\vector\windows_fingerprint.ps1 -Out fingerprint_load.json -SampleSeconds 20

Output: one JSON file. Unknown values stay null; nothing is guessed.
#>
param(
    [string]$Out = "fingerprint.json",
    [int]$SampleSeconds = 0
)
$ErrorActionPreference = "Continue"

function Try-Get($block) { try { & $block } catch { $null } }

$cpu = Try-Get { Get-CimInstance Win32_Processor | Select-Object Name, Manufacturer, NumberOfCores,
        NumberOfLogicalProcessors, MaxClockSpeed, CurrentClockSpeed, L2CacheSize, L3CacheSize }
$board = Try-Get { Get-CimInstance Win32_BaseBoard | Select-Object Manufacturer, Product, Version }
$bios = Try-Get { Get-CimInstance Win32_BIOS | Select-Object Manufacturer, SMBIOSBIOSVersion, ReleaseDate }
# Speed = module rating; ConfiguredClockSpeed = what the board runs it at (XMP on or off).
$ram = Try-Get { Get-CimInstance Win32_PhysicalMemory | Select-Object Manufacturer, PartNumber,
        Capacity, Speed, ConfiguredClockSpeed, DeviceLocator }
$os = Try-Get { Get-CimInstance Win32_OperatingSystem | Select-Object Caption, Version, BuildNumber, OSArchitecture }
$power = Try-Get { (powercfg /getactivescheme) -join " " }
$gpuWmi = Try-Get { Get-CimInstance Win32_VideoController | Select-Object Name, DriverVersion, DriverDate, PNPDeviceID }

$smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
$fields = "name,uuid,pci.bus_id,driver_version,vbios_version,pcie.link.gen.current,pcie.link.gen.max," +
          "pcie.link.width.current,pcie.link.width.max,clocks.sm,clocks.mem,clocks.max.sm,clocks.max.mem," +
          "power.draw,power.limit,power.default_limit,temperature.gpu,fan.speed,pstate,memory.total,utilization.gpu"
$gpu = $null; $cudaDriver = $null; $samples = @()
if ($smi) {
    $gpu = Try-Get { (& nvidia-smi --query-gpu=$fields --format=csv,nounits) | ConvertFrom-Csv }
    $cudaDriver = Try-Get { ((& nvidia-smi) | Select-String "CUDA Version:\s*([0-9.]+)").Matches[0].Groups[1].Value }
    for ($i = 0; $i -lt ($SampleSeconds * 2); $i++) {
        $s = Try-Get { (& nvidia-smi --query-gpu=timestamp,pcie.link.gen.current,pcie.link.width.current,clocks.sm,clocks.mem,power.draw,temperature.gpu,pstate,utilization.gpu --format=csv,nounits) | ConvertFrom-Csv }
        if ($s) { $samples += $s }
        Start-Sleep -Milliseconds 500
    }
}
$nvcc = Get-Command nvcc -ErrorAction SilentlyContinue
$toolkit = if ($nvcc) { Try-Get { ((& nvcc --version) | Select-String "release ([0-9.]+)").Matches[0].Groups[1].Value } } else { $null }

[ordered]@{
    schema = "constellation.vector.windows_fingerprint/v1"
    taken_utc = (Get-Date).ToUniversalTime().ToString("o")
    read_only = $true
    os = $os; power_scheme = $power; cpu = $cpu; board = $board; bios = $bios; ram = $ram
    gpu_wmi = $gpuWmi; gpu_nvidia_smi = $gpu
    cuda_driver_api_version = $cudaDriver; cuda_toolkit_nvcc = $toolkit
    load_samples = $samples
    notes = @(
        "pcie.link.gen.current is only meaningful under load (the link downshifts at idle).",
        "RAM ConfiguredClockSpeed below Speed means XMP is off or not applied; report, do not change.",
        "Expected (owner, last known): i5-9600K, GTX 1080, MSI MPG Z390 Gaming Plus, 32 GB DDR4-3200 16-18-18-36, PCIe 3.0 x16. Unverified until this file says so."
    )
} | ConvertTo-Json -Depth 6 | Out-File -Encoding utf8 $Out
Write-Host "wrote $Out"
