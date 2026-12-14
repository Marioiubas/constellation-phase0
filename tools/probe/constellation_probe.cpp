// constellation_probe.cpp — Phase 0 item 3 topology probe (v1).
//
// Single-executable Windows tool. Enumerates every graphics adapter view of
// the system, correlates identities across APIs, and emits one deterministic
// JSON manifest. THE PROBE NEVER GUESSES: anything it cannot correlate or
// query is emitted as "unresolved"/"unavailable", never inferred.
//
// Authorized under phase0-execution-authorization-v1 (hardware_track:
// topology_probe_implementation). Output is OBSERVATION input for the
// observed-manifest validator (tools/observed_manifest.py); it is not G1
// evidence by itself.
//
// Build (on the bench, VS2022 x64 Native Tools prompt):
//   cmake -B build -S . && cmake --build build --config Release
// Usage:
//   constellation_probe --json out.json --session <id> --condition idle|load
//   constellation_probe --summary              human-readable table
//
// Drift checking is NOT done in this binary. The former --verify text scan was
// fail-open (board ruling) and was removed; use the parsing validator:
//   python tools/observed_manifest.py --drift-topology <baseline.json> <now.json>
//
// Run TWICE per acceptance session: once idle, once while the sanity load is
// running (negotiated links can differ; the validator consumes both).
//
// Scope notes (v1, recorded deliberately):
//  - Link state comes from PCI DEVPKEYs (vendor-neutral, works for NVIDIA and
//    AMD). NVML corroboration is a later addition, not required for
//    acceptance. CUDA enumeration is deferred (LAB-A/LAB-B acceptance does
//    not need it; the probe marks the section "deferred").
//  - Bridge chains are recorded VERBATIM; CPU-vs-chipset classification is
//    the independent reviewer's call, entered into the operator file.

#ifndef UNICODE
#define UNICODE
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <winternl.h>
#include <initguid.h>
#include <devguid.h>
#include <dxgi1_6.h>
#include <d3d12.h>
#include <d3dkmthk.h>
#include <setupapi.h>
#include <cfgmgr32.h>
#include <devpkey.h>
#include <pciprop.h>
#include <bcrypt.h>

// Vulkan is OPTIONAL at build time: the probe emits an explicit
// "not compiled" note when the SDK headers are absent — never a guess.
#if defined(__has_include)
#  if __has_include(<vulkan/vulkan.h>)
#    define CONSTELLATION_HAVE_VULKAN 1
#    include <vulkan/vulkan.h>
#  endif
#endif

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#pragma comment(lib, "dxgi.lib")
#pragma comment(lib, "d3d12.lib")
#pragma comment(lib, "gdi32.lib")
#pragma comment(lib, "setupapi.lib")
#pragma comment(lib, "cfgmgr32.lib")
#pragma comment(lib, "user32.lib")
#pragma comment(lib, "bcrypt.lib")
#pragma comment(lib, "advapi32.lib")

// 1.2.0: fixed-width canonical hex emission + fatal hostname acquisition.
// Must equal EXPECTED_PROBE_VERSION in tools/observed_manifest.py.
static const char* kProbeVersion = "constellation-probe/1.2.0";
static const char* kSchema = "constellation-topology-probe/1";

// ----------------------------------------------------------------- utilities

static std::string Narrow(const wchar_t* w) {
    // WideCharToMultiByte with -1 RETURNS a size that includes the terminating
    // null; the buffer must hold all n bytes (finding 1: the previous n-1
    // allocation was a one-byte overflow).
    if (!w) return {};
    int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    if (n <= 0) return {};
    std::string s(static_cast<size_t>(n), '\0');
    if (!WideCharToMultiByte(CP_UTF8, 0, w, -1, s.data(), n, nullptr, nullptr))
        return {};
    s.resize(static_cast<size_t>(n - 1));
    return s;
}

// ---------------------------------- SHA-256 self-hash via Windows CNG (BCrypt)
// Board ruling: an evidence tool must not maintain its own cryptographic
// primitive. Bench acceptance must confirm this hash equals
// `Get-FileHash -Algorithm SHA256` over the same binary.

static std::string HashSelf() {
    wchar_t path[MAX_PATH];
    if (!GetModuleFileNameW(nullptr, path, MAX_PATH)) return "unavailable";
    std::ifstream f(path, std::ios::binary);
    if (!f) return "unavailable";

    std::string out = "unavailable";
    BCRYPT_ALG_HANDLE alg = nullptr;
    if (BCryptOpenAlgorithmProvider(&alg, BCRYPT_SHA256_ALGORITHM,
                                    nullptr, 0) != 0)
        return out;
    BCRYPT_HASH_HANDLE hash = nullptr;
    if (BCryptCreateHash(alg, &hash, nullptr, 0, nullptr, 0, 0) == 0) {
        char buf[1 << 16];
        bool ok = true;
        while (f.read(buf, sizeof(buf)) || f.gcount()) {
            if (BCryptHashData(hash, (PUCHAR)buf, (ULONG)f.gcount(), 0) != 0) {
                ok = false;
                break;
            }
        }
        // A stream error mid-file would otherwise yield a well-formed hash
        // of a TRUNCATED byte stream — indistinguishable downstream from a
        // real hash. Only a clean EOF may produce a digest.
        if (f.bad()) ok = false;
        UCHAR digest[32];
        if (ok && BCryptFinishHash(hash, digest, sizeof(digest), 0) == 0) {
            char hex[65];
            for (int i = 0; i < 32; ++i)
                snprintf(hex + 2 * i, 3, "%02x", digest[i]);
            out.assign(hex, 64);
        }
        BCryptDestroyHash(hash);
    }
    BCryptCloseAlgorithmProvider(alg, 0);
    return out;
}

static std::string JsonEscape(const std::string& in) {
    std::string out;
    out.reserve(in.size() + 8);
    for (unsigned char c : in) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) { char b[8]; snprintf(b, 8, "\\u%04x", c); out += b; }
                else out += (char)c;
        }
    }
    return out;
}

// Fixed-width hex so the per-field values are canonical and match the
// hardware_identity grammar exactly (VEN 4, DEV 4, SUBSYS 8, REV 2 digits);
// the validator cross-checks the two representations.
static std::string Hex(uint32_t v, int width) {
    char b[24]; snprintf(b, 24, "0x%0*X", width, v); return b;
}
static std::string HexLuid(LUID l) {
    char b[32];
    snprintf(b, 32, "0x%08lX%08lX", (unsigned long)l.HighPart, (unsigned long)l.LowPart);
    return b;
}

// ----------------------------------------------------------------- data model

struct LinkState { int cur_gen = -1, cur_width = -1, max_gen = -1, max_width = -1; };

struct PciInfo {
    bool resolved = false;
    uint32_t bus = 0, device = 0, function = 0;
    std::string instance_id, location;
    LinkState link;
    std::vector<std::string> parent_bridge_chain;
};

struct DisplayInfo { uint32_t width = 0, height = 0; double refresh_hz = 0.0; };

struct VulkanInfo {
    bool present = false;
    std::string correlation = "unresolved";   // "luid" when deviceLUID matches
    uint32_t api_version = 0, driver_version = 0;
    std::string device_uuid;
    uint32_t device_group_size = 0;
};

struct AdapterRec {
    std::string description, luid, hardware_identity;
    uint32_t vendor = 0, device = 0, subsys = 0, revision = 0;
    uint64_t dedicated_vram = 0, shared_mem = 0;
    uint64_t budget_local = 0, budget_nonlocal = 0;
    std::string umd_version;
    bool software = false;
    // d3d12 caps
    std::string feature_level = "unavailable", shader_model = "unavailable";
    int raytracing_tier = -1, mesh_shader_tier = -1;
    int uma = -1, cache_coherent_uma = -1, cross_adapter_row_major = -1;
    PciInfo pci;
    std::vector<DisplayInfo> displays;
    VulkanInfo vk;
    LUID raw_luid{};
};

// ----------------------------------------------------------------- PCI layer

static void QueryPci(AdapterRec& a) {
    // LUID -> kernel adapter -> bus/device/function.
    D3DKMT_OPENADAPTERFROMLUID open{};
    open.AdapterLuid = a.raw_luid;
    if (D3DKMTOpenAdapterFromLuid(&open) != 0) return;
    D3DKMT_ADAPTERADDRESS addr{};
    D3DKMT_QUERYADAPTERINFO q{};
    q.hAdapter = open.hAdapter;
    q.Type = KMTQAITYPE_ADAPTERADDRESS;
    q.pPrivateDriverData = &addr;
    q.PrivateDriverDataSize = sizeof(addr);
    NTSTATUS st = D3DKMTQueryAdapterInfo(&q);
    D3DKMT_CLOSEADAPTER close{ open.hAdapter };
    D3DKMTCloseAdapter(&close);
    if (st != 0) return;
    a.pci.bus = addr.BusNumber;
    a.pci.device = addr.DeviceNumber;
    a.pci.function = addr.FunctionNumber;

    // Find the matching SetupAPI display-class device by bus/address.
    HDEVINFO di = SetupDiGetClassDevsW(&GUID_DEVCLASS_DISPLAY, nullptr, nullptr,
                                       DIGCF_PRESENT);
    if (di == INVALID_HANDLE_VALUE) return;
    SP_DEVINFO_DATA dd{ sizeof(SP_DEVINFO_DATA) };
    for (DWORD i = 0; SetupDiEnumDeviceInfo(di, i, &dd); ++i) {
        DWORD bus = 0, address = 0, type = 0;
        if (!SetupDiGetDeviceRegistryPropertyW(di, &dd, SPDRP_BUSNUMBER, &type,
                (PBYTE)&bus, sizeof(bus), nullptr)) continue;
        if (!SetupDiGetDeviceRegistryPropertyW(di, &dd, SPDRP_ADDRESS, &type,
                (PBYTE)&address, sizeof(address), nullptr)) continue;
        if (bus != a.pci.bus || (address >> 16) != a.pci.device ||
            (address & 0xFFFF) != a.pci.function) continue;

        a.pci.resolved = true;
        wchar_t buf[1024];
        if (SetupDiGetDeviceInstanceIdW(di, &dd, buf, 1024, nullptr))
            a.pci.instance_id = Narrow(buf);
        if (SetupDiGetDeviceRegistryPropertyW(di, &dd, SPDRP_LOCATION_INFORMATION,
                &type, (PBYTE)buf, sizeof(buf), nullptr))
            a.pci.location = Narrow(buf);

        DEVPROPTYPE pt = 0;
        auto getU32 = [&](const DEVPROPKEY& key, int& out) {
            UINT32 v = 0;
            if (SetupDiGetDevicePropertyW(di, &dd, &key, &pt, (PBYTE)&v,
                                          sizeof(v), nullptr, 0))
                out = (int)v;
        };
        getU32(DEVPKEY_PciDevice_CurrentLinkSpeed, a.pci.link.cur_gen);
        getU32(DEVPKEY_PciDevice_CurrentLinkWidth, a.pci.link.cur_width);
        getU32(DEVPKEY_PciDevice_MaxLinkSpeed, a.pci.link.max_gen);
        getU32(DEVPKEY_PciDevice_MaxLinkWidth, a.pci.link.max_width);

        // Parent bridge chain, verbatim, root-most last.
        DEVINST cur = dd.DevInst, parent = 0;
        while (CM_Get_Parent(&parent, cur, 0) == CR_SUCCESS) {
            wchar_t id[MAX_DEVICE_ID_LEN];
            if (CM_Get_Device_IDW(parent, id, MAX_DEVICE_ID_LEN, 0) != CR_SUCCESS)
                break;
            a.pci.parent_bridge_chain.push_back(Narrow(id));
            cur = parent;
        }
        break;
    }
    SetupDiDestroyDeviceInfoList(di);
}

// ----------------------------------------------------------------- displays

static void QueryDisplays(std::vector<AdapterRec>& adapters) {
    UINT32 nPath = 0, nMode = 0;
    if (GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, &nPath, &nMode) !=
        ERROR_SUCCESS) return;
    std::vector<DISPLAYCONFIG_PATH_INFO> paths(nPath);
    std::vector<DISPLAYCONFIG_MODE_INFO> modes(nMode);
    if (QueryDisplayConfig(QDC_ONLY_ACTIVE_PATHS, &nPath, paths.data(), &nMode,
                           modes.data(), nullptr) != ERROR_SUCCESS) return;
    paths.resize(nPath); modes.resize(nMode);
    for (const auto& p : paths) {
        for (auto& a : adapters) {
            if (a.raw_luid.LowPart != p.sourceInfo.adapterId.LowPart ||
                a.raw_luid.HighPart != p.sourceInfo.adapterId.HighPart) continue;
            DisplayInfo d;
            if (p.sourceInfo.modeInfoIdx < nMode) {
                const auto& m = modes[p.sourceInfo.modeInfoIdx];
                d.width = m.sourceMode.width;
                d.height = m.sourceMode.height;
            }
            const auto& rr = p.targetInfo.refreshRate;
            if (rr.Denominator) d.refresh_hz = (double)rr.Numerator / rr.Denominator;
            a.displays.push_back(d);
        }
    }
}

// ----------------------------------------------------------------- Vulkan (optional)

static void QueryVulkan(std::vector<AdapterRec>& adapters, std::string& note,
                        int& group_count) {
    group_count = -1;
#ifndef CONSTELLATION_HAVE_VULKAN
    (void)adapters;
    note = "vulkan headers not present at build time";
    return;
#else
    // RAII so the library handle is released on every path, including the
    // early error returns (board hardening item).
    struct LibGuard {
        HMODULE h;
        ~LibGuard() { if (h) FreeLibrary(h); }
    };
    HMODULE lib = LoadLibraryW(L"vulkan-1.dll");
    if (!lib) { note = "vulkan-1.dll not present"; return; }
    LibGuard guard{ lib };
    auto gipa = (PFN_vkGetInstanceProcAddr)GetProcAddress(lib,
        "vkGetInstanceProcAddr");
    if (!gipa) { note = "vkGetInstanceProcAddr missing"; return; }
    auto vkCreateInstance =
        (PFN_vkCreateInstance)gipa(nullptr, "vkCreateInstance");
    VkApplicationInfo app{ VK_STRUCTURE_TYPE_APPLICATION_INFO };
    app.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo ci{ VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
    ci.pApplicationInfo = &app;
    VkInstance inst = VK_NULL_HANDLE;
    if (!vkCreateInstance || vkCreateInstance(&ci, nullptr, &inst) != VK_SUCCESS) {
        note = "instance creation failed"; return;
    }
    auto vkEnum = (PFN_vkEnumeratePhysicalDevices)gipa(inst,
        "vkEnumeratePhysicalDevices");
    auto vkProps2 = (PFN_vkGetPhysicalDeviceProperties2)gipa(inst,
        "vkGetPhysicalDeviceProperties2");
    auto vkGroups = (PFN_vkEnumeratePhysicalDeviceGroups)gipa(inst,
        "vkEnumeratePhysicalDeviceGroups");
    auto vkDestroy = (PFN_vkDestroyInstance)gipa(inst, "vkDestroyInstance");
    if (vkEnum && vkProps2) {
        uint32_t n = 0;
        vkEnum(inst, &n, nullptr);
        std::vector<VkPhysicalDevice> devs(n);
        vkEnum(inst, &n, devs.data());
        for (auto d : devs) {
            VkPhysicalDeviceIDProperties idp{
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES };
            VkPhysicalDeviceProperties2 p2{
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &idp };
            vkProps2(d, &p2);
            for (auto& a : adapters) {
                if (!idp.deviceLUIDValid) continue;
                if (memcmp(idp.deviceLUID, &a.raw_luid, sizeof(LUID)) != 0)
                    continue;
                a.vk.present = true;
                a.vk.correlation = "luid";
                a.vk.api_version = p2.properties.apiVersion;
                a.vk.driver_version = p2.properties.driverVersion;
                char u[64];
                for (uint32_t i = 0; i < VK_UUID_SIZE; ++i)
                    snprintf(u + 2 * i, 4, "%02x", idp.deviceUUID[i]);
                a.vk.device_uuid = std::string(u, 32);
            }
        }
    }
    if (vkGroups) {
        uint32_t g = 0;
        vkGroups(inst, &g, nullptr);
        group_count = (int)g;
        // Per-group membership matching by LUID is deferred; the manifest
        // records only the global device_group_count.
    }
    if (vkDestroy) vkDestroy(inst, nullptr);
#endif  // CONSTELLATION_HAVE_VULKAN
}

// ----------------------------------------------------------------- DXGI/D3D12

static std::vector<AdapterRec> EnumerateAdapters() {
    std::vector<AdapterRec> out;
    IDXGIFactory6* factory = nullptr;
    if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory)))) return out;
    for (UINT i = 0;; ++i) {
        IDXGIAdapter4* ad = nullptr;
        HRESULT hr = factory->EnumAdapterByGpuPreference(
            i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&ad));
        if (hr == DXGI_ERROR_NOT_FOUND) break;
        if (FAILED(hr) || !ad) {
            // Any other enumeration error (OOM, mid-run TDR) must stop the
            // walk, not dereference null; the short adapter list then fails
            // the validator's count check — fail-closed downstream.
            fprintf(stderr, "warning: adapter enumeration aborted at index "
                            "%u (hr=0x%08lX)\n", i, (unsigned long)hr);
            break;
        }
        DXGI_ADAPTER_DESC3 d{};
        ad->GetDesc3(&d);
        AdapterRec a;
        a.description = Narrow(d.Description);
        a.raw_luid = d.AdapterLuid;
        a.luid = HexLuid(d.AdapterLuid);
        a.vendor = d.VendorId; a.device = d.DeviceId;
        a.subsys = d.SubSysId; a.revision = d.Revision;
        a.dedicated_vram = d.DedicatedVideoMemory;
        a.shared_mem = d.SharedSystemMemory;
        a.software = (d.Flags & DXGI_ADAPTER_FLAG3_SOFTWARE) != 0;
        DXGI_QUERY_VIDEO_MEMORY_INFO mi{};
        if (SUCCEEDED(ad->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL,
                                               &mi)))
            a.budget_local = mi.Budget;
        if (SUCCEEDED(ad->QueryVideoMemoryInfo(
                0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mi)))
            a.budget_nonlocal = mi.Budget;
        LARGE_INTEGER umd{};
        if (SUCCEEDED(ad->CheckInterfaceSupport(__uuidof(IDXGIDevice), &umd))) {
            char b[64];
            snprintf(b, 64, "%u.%u.%u.%u", (UINT)HIWORD(umd.HighPart),
                     (UINT)LOWORD(umd.HighPart), (UINT)HIWORD(umd.LowPart),
                     (UINT)LOWORD(umd.LowPart));
            a.umd_version = b;
        }
        if (!a.software) {
            ID3D12Device* dev = nullptr;
            if (SUCCEEDED(D3D12CreateDevice(ad, D3D_FEATURE_LEVEL_11_0,
                                            IID_PPV_ARGS(&dev)))) {
                D3D_FEATURE_LEVEL lvls[] = { D3D_FEATURE_LEVEL_12_2,
                    D3D_FEATURE_LEVEL_12_1, D3D_FEATURE_LEVEL_12_0,
                    D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0 };
                D3D12_FEATURE_DATA_FEATURE_LEVELS fl{ _countof(lvls), lvls };
                if (SUCCEEDED(dev->CheckFeatureSupport(
                        D3D12_FEATURE_FEATURE_LEVELS, &fl, sizeof(fl)))) {
                    char b[8];
                    snprintf(b, 8, "%d_%d", fl.MaxSupportedFeatureLevel >> 12,
                             (fl.MaxSupportedFeatureLevel >> 8) & 0xF);
                    a.feature_level = b;
                }
                for (int sm = 0x68; sm >= 0x60; --sm) {
                    D3D12_FEATURE_DATA_SHADER_MODEL s{ (D3D_SHADER_MODEL)sm };
                    if (SUCCEEDED(dev->CheckFeatureSupport(
                            D3D12_FEATURE_SHADER_MODEL, &s, sizeof(s)))) {
                        char b[8];
                        snprintf(b, 8, "%d_%d", s.HighestShaderModel >> 4,
                                 s.HighestShaderModel & 0xF);
                        a.shader_model = b;
                        break;
                    }
                }
                D3D12_FEATURE_DATA_D3D12_OPTIONS o0{};
                if (SUCCEEDED(dev->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS,
                                                       &o0, sizeof(o0))))
                    a.cross_adapter_row_major =
                        o0.CrossAdapterRowMajorTextureSupported ? 1 : 0;
                D3D12_FEATURE_DATA_D3D12_OPTIONS5 o5{};
                if (SUCCEEDED(dev->CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS5, &o5, sizeof(o5))))
                    a.raytracing_tier = (int)o5.RaytracingTier;
                D3D12_FEATURE_DATA_D3D12_OPTIONS7 o7{};
                if (SUCCEEDED(dev->CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS7, &o7, sizeof(o7))))
                    a.mesh_shader_tier = (int)o7.MeshShaderTier;
                D3D12_FEATURE_DATA_ARCHITECTURE1 ar{};
                if (SUCCEEDED(dev->CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE1,
                                                       &ar, sizeof(ar)))) {
                    a.uma = ar.UMA ? 1 : 0;
                    a.cache_coherent_uma = ar.CacheCoherentUMA ? 1 : 0;
                }
                dev->Release();
            }
            QueryPci(a);
        }
        {
            char b[128];
            snprintf(b, 128, "VEN_%04X&DEV_%04X&SUBSYS_%08X&REV_%02X@%u.%u.%u",
                     a.vendor, a.device, a.subsys, a.revision, a.pci.bus,
                     a.pci.device, a.pci.function);
            a.hardware_identity = b;
        }
        out.push_back(a);
        ad->Release();
    }
    factory->Release();
    std::sort(out.begin(), out.end(),
              [](const AdapterRec& x, const AdapterRec& y) {
                  return x.hardware_identity < y.hardware_identity;
              });
    return out;
}

// ----------------------------------------------------------------- output

static std::string BuildJson(std::vector<AdapterRec>& adapters,
                             const std::string& vk_note, int vk_groups,
                             const std::string& session_id,
                             const std::string& condition,
                             const std::string& hostName) {
    std::ostringstream o;
    OSVERSIONINFOEXW osv{ sizeof(osv) };   // build via RtlGetVersion for truth
    typedef LONG(WINAPI* RtlGetVersionFn)(PRTL_OSVERSIONINFOW);
    if (auto f = (RtlGetVersionFn)GetProcAddress(
            GetModuleHandleW(L"ntdll.dll"), "RtlGetVersion"))
        f((PRTL_OSVERSIONINFOW)&osv);
    SYSTEM_INFO si{};
    GetNativeSystemInfo(&si);
    MEMORYSTATUSEX ms{ sizeof(ms) };
    GlobalMemoryStatusEx(&ms);

    char utc[32];
    { time_t now = time(nullptr); struct tm g; gmtime_s(&g, &now);
      strftime(utc, sizeof(utc), "%Y-%m-%dT%H:%M:%SZ", &g); }
    o << "{\n\"schema\": \"" << kSchema << "\",\n\"probe_version\": \""
      << kProbeVersion << "\",\n";
    o << "\"session\": {\"session_id\": \"" << JsonEscape(session_id)
      << "\", \"condition\": \"" << JsonEscape(condition)
      << "\", \"captured_utc\": \"" << utc
      << "\", \"host_name\": \"" << JsonEscape(hostName) << "\"},\n";
    o << "\"probe_binary_sha256\": \"" << HashSelf() << "\",\n";
    // os_build is "<build>.<UBR>" (e.g. "26200.9168") so the validator can
    // compare it literally against the pinned OS and the operator record.
    // A failed UBR read emits ".0", which fails the pin — fail-closed.
    DWORD ubr = 0, ubrSize = sizeof(ubr);
    RegGetValueW(HKEY_LOCAL_MACHINE,
                 L"SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion", L"UBR",
                 RRF_RT_REG_DWORD, nullptr, &ubr, &ubrSize);
    o << "\"host\": {\"os_build\": \"" << osv.dwBuildNumber << "." << ubr
      << "\", \"os_version\": \"" << osv.dwMajorVersion << "."
      << osv.dwMinorVersion
      << "\", \"processors\": " << si.dwNumberOfProcessors
      << ", \"memory_mb\": " << (ms.ullTotalPhys >> 20) << "},\n";
    o << "\"vulkan_global\": {\"note\": \"" << JsonEscape(vk_note)
      << "\", \"device_group_count\": " << vk_groups << "},\n";
    o << "\"adapters\": [\n";
    for (size_t i = 0; i < adapters.size(); ++i) {
        const auto& a = adapters[i];
        o << "{\n";
        o << " \"description\": \"" << JsonEscape(a.description) << "\",\n";
        o << " \"hardware_identity\": \"" << a.hardware_identity << "\",\n";
        o << " \"luid\": \"" << a.luid << "\",\n";
        o << " \"vendor_id\": \"" << Hex(a.vendor, 4) << "\", \"device_id\": \""
          << Hex(a.device, 4) << "\", \"subsys_id\": \"" << Hex(a.subsys, 8)
          << "\", \"revision\": \"" << Hex(a.revision, 2) << "\",\n";
        o << " \"software_adapter\": " << (a.software ? "true" : "false") << ",\n";
        o << " \"dedicated_vram_mb\": " << (a.dedicated_vram >> 20)
          << ", \"shared_mem_mb\": " << (a.shared_mem >> 20)
          << ", \"budget_local_mb\": " << (a.budget_local >> 20)
          << ", \"budget_nonlocal_mb\": " << (a.budget_nonlocal >> 20) << ",\n";
        o << " \"umd_version\": \"" << a.umd_version << "\",\n";
        o << " \"d3d12\": {\"feature_level\": \"" << a.feature_level
          << "\", \"shader_model\": \"" << a.shader_model
          << "\", \"raytracing_tier\": " << a.raytracing_tier
          << ", \"mesh_shader_tier\": " << a.mesh_shader_tier
          << ", \"uma\": " << a.uma
          << ", \"cache_coherent_uma\": " << a.cache_coherent_uma
          << ", \"cross_adapter_row_major_texture_supported\": "
          << a.cross_adapter_row_major << "},\n";
        o << " \"pci\": {\"resolved\": " << (a.pci.resolved ? "true" : "false")
          << ", \"bus\": " << a.pci.bus << ", \"device\": " << a.pci.device
          << ", \"function\": " << a.pci.function << ",\n"
          << "  \"instance_id\": \"" << JsonEscape(a.pci.instance_id)
          << "\", \"location\": \"" << JsonEscape(a.pci.location) << "\",\n"
          << "  \"link\": {\"cur_speed_gen\": " << a.pci.link.cur_gen
          << ", \"cur_width\": " << a.pci.link.cur_width
          << ", \"max_speed_gen\": " << a.pci.link.max_gen
          << ", \"max_width\": " << a.pci.link.max_width << "},\n"
          << "  \"parent_bridge_chain\": [";
        for (size_t j = 0; j < a.pci.parent_bridge_chain.size(); ++j)
            o << (j ? ", " : "") << "\""
              << JsonEscape(a.pci.parent_bridge_chain[j]) << "\"";
        o << "]},\n";
        o << " \"displays\": [";
        for (size_t j = 0; j < a.displays.size(); ++j) {
            const auto& d = a.displays[j];
            o << (j ? ", " : "") << "{\"width\": " << d.width << ", \"height\": "
              << d.height << ", \"refresh_hz\": " << d.refresh_hz << "}";
        }
        o << "],\n";
        o << " \"vulkan\": {\"present\": " << (a.vk.present ? "true" : "false")
          << ", \"correlation\": \"" << a.vk.correlation
          << "\", \"api_version\": " << a.vk.api_version
          << ", \"driver_version_raw\": " << a.vk.driver_version
          << ", \"device_uuid\": \"" << a.vk.device_uuid << "\"},\n";
        o << " \"cuda\": {\"status\": \"deferred\"}\n";
        o << "}" << (i + 1 < adapters.size() ? "," : "") << "\n";
    }
    o << "]\n}\n";
    return o.str();
}

int main(int argc, char** argv) {
    std::string mode = "--json", out_path, session_id, condition;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--summary") mode = a;
        else if (a == "--verify" || a == "--drift-topology") {
            // Board ruling: the in-binary text-scan drift check was fail-open
            // (malformed JSON, wrong schema, duplicated fields, or injected
            // matching strings could pass). It is REMOVED, not reimplemented
            // here — drift validation lives in the parsing validator.
            fprintf(stderr,
                "error: in-binary drift checking was removed (fail-open text "
                "scan).\nUse the parsing validator instead:\n"
                "  python tools/observed_manifest.py --drift-topology "
                "<baseline.json> <current.json>\n"
                "It parses both files, enforces schema and identity "
                "uniqueness (LUIDs,\nhardware identities, PnP instance paths), "
                "and compares the stable\nidentity tuples. This binary neither "
                "accepts nor rejects drift.\n");
            return 2;
        }
        else if (a == "--session" && i + 1 < argc) session_id = argv[++i];
        else if (a == "--condition" && i + 1 < argc) condition = argv[++i];
        else if (a == "--json") {
            // Only consume a following non-flag token as the output path;
            // otherwise "--json --summary ..." silently writes a file
            // literally named "--summary".
            if (i + 1 < argc && argv[i + 1][0] != '-') out_path = argv[++i];
        }
    }
    if (mode == "--json") {
        if (session_id.empty() || (condition != "idle" && condition != "load")) {
            fprintf(stderr, "error: --json requires --session <id> and "
                            "--condition idle|load (acceptance captures must be "
                            "session-bound; see finding 5)\n");
            return 2;
        }
    }
    // Session host binding must never rest on a shared fallback string: two
    // failed hostname reads would "match" each other. Failure is fatal.
    wchar_t host[MAX_COMPUTERNAME_LENGTH + 1];
    DWORD hn = MAX_COMPUTERNAME_LENGTH + 1;
    if (!GetComputerNameW(host, &hn)) {
        fprintf(stderr, "error: GetComputerNameW failed; session host "
                        "binding cannot be recorded — refusing to run\n");
        return 5;
    }
    std::string hostName = Narrow(host);
    if (hostName.empty()) {
        fprintf(stderr, "error: hostname converted to an empty string; "
                        "refusing to run\n");
        return 5;
    }
    auto adapters = EnumerateAdapters();
    bool any_hw = std::any_of(adapters.begin(), adapters.end(),
                              [](const AdapterRec& a) { return !a.software; });
    if (adapters.empty() || !any_hw) {
        fprintf(stderr, "error: adapter enumeration returned %zu adapter(s), "
                        "none of them hardware; refusing to emit a manifest "
                        "(board hardening item)\n", adapters.size());
        return 3;
    }
    QueryDisplays(adapters);
    std::string vk_note = "ok";
    int vk_groups = -1;
    QueryVulkan(adapters, vk_note, vk_groups);
    std::string json = BuildJson(adapters, vk_note, vk_groups, session_id,
                                 condition.empty() ? "unbound" : condition,
                                 hostName);

    if (mode == "--summary") {
        for (const auto& a : adapters) {
            printf("%-44s %s  link cur Gen%d x%d / max Gen%d x%d  vram %llu MB  "
                   "displays %zu  xadapter-rowmajor %d\n",
                   a.description.c_str(), a.hardware_identity.c_str(),
                   a.pci.link.cur_gen, a.pci.link.cur_width, a.pci.link.max_gen,
                   a.pci.link.max_width,
                   (unsigned long long)(a.dedicated_vram >> 20),
                   a.displays.size(), a.cross_adapter_row_major);
        }
        return 0;
    }
    if (!out_path.empty()) {
        std::ofstream f(out_path, std::ios::binary);
        if (!f) {
            fprintf(stderr, "error: cannot open %s for writing\n",
                    out_path.c_str());
            return 4;
        }
        f << json;
        f.flush();
        if (!f) {
            fprintf(stderr, "error: write to %s failed\n", out_path.c_str());
            return 4;
        }
        printf("wrote %s\n", out_path.c_str());
    } else {
        fputs(json.c_str(), stdout);
        if (fflush(stdout) != 0 || ferror(stdout)) {
            fprintf(stderr, "error: write to stdout failed (redirection "
                            "target full or closed?)\n");
            return 4;
        }
    }
    return 0;
}
