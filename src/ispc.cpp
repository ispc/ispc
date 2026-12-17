/*
  Copyright (c) 2010-2026, Intel Corporation

  SPDX-License-Identifier: BSD-3-Clause
*/

/** @file ispc.cpp
    @brief ispc global definitions
*/

#include "ispc.h"
#include "llvmutil.h"
#include "module.h"
#include "util.h"

#include <sstream>
#include <stdarg.h> /* va_list, va_start, va_arg, va_end */
#include <stdio.h>
#include <unordered_map>
#ifdef ISPC_HOST_IS_WINDOWS
#include <direct.h>
#include <windows.h>
#define strcasecmp stricmp
#include <intrin.h>
#else // !ISPC_HOST_IS_WINDOWS
#include <sys/types.h>
#include <unistd.h>
#endif // ISPC_HOST_IS_WINDOWS

#include <llvm/ADT/StringExtras.h>
#include <llvm/ADT/StringSet.h>
#include <llvm/BinaryFormat/Dwarf.h>
#include <llvm/CodeGen/TargetLowering.h>
#include <llvm/CodeGen/TargetSubtargetInfo.h>
#include <llvm/IR/Attributes.h>
#include <llvm/IR/DIBuilder.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/DebugInfo.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/MC/MCSubtargetInfo.h>
#include <llvm/MC/TargetRegistry.h>
#include <llvm/Support/CodeGen.h>
#include <llvm/Support/CommandLine.h>
#include <llvm/Support/TargetSelect.h>
#include <llvm/Target/TargetMachine.h>
#include <llvm/Target/TargetOptions.h>
#include <llvm/TargetParser/Host.h>
#if defined(ISPC_ARM_ENABLED)
#include <llvm/TargetParser/AArch64TargetParser.h>
#include <llvm/TargetParser/ARMTargetParser.h>
#endif // ISPC_ARM_ENABLED

using CodegenOptLevel = llvm::CodeGenOptLevel;

using namespace ispc;

Globals *ispc::g;
Module *ispc::m;

///////////////////////////////////////////////////////////////////////////
// Target

#if defined(ISPC_ARM_ENABLED)
// Retrieve the target features for a given ARM/AARCH64 architecture and CPU
// Detecting hardware-supported ARM features across different platforms (e.g., Linux, macOS, Windows) much more trickier
// and fragmented than on x86, with each operating system offering distinct methods and limitations.
// 1. Platform-Specific APIs:
// Linux: Uses getauxval to query hardware capabilities via HWCAP and HWCAP2 bitmasks, which are well-documented and
// relatively straightforward. However, it does not allow direct user-space access to system registers like
// ID_AA64PFR0_EL1.
// macOS: Relies on sysctl and sysctlbyname APIs, which expose only a subset of ARM features through
// keys like hw.optional.arm.*. Privileged registers are inaccessible, and the exposed keys may not cover all hardware
// features.
// Windows: Provides limited detection through IsProcessorFeaturePresent, which covers only a handful of
// high-level ARM features like NEON and SVE. Direct access to hardware registers is not supported in user space.
// 2. Access Restrictions:
// Privileged system registers such as ID_AA64PFR0_EL1 and ID_AA64ISAR0_EL1, which contain detailed feature information,
// are typically accessible only in kernel space. This restriction is consistent across platforms, making runtime
// hardware queries difficult for user-space applications.
// 3. Inconsistent Feature Exposure:
// Some platforms provide granular details about specific features (e.g., Linux's HWCAP2_SVE), while others offer only
// high-level abstractions (e.g., macOS's hw.optional.AdvSIMD). Missing or undocumented keys on macOS and limited APIs
// on Windows make comprehensive feature detection unreliable.
// Example of attempt to detect features across platforms can be found in llvm::sys::getHostCPUFeatures()
// in llvm/lib/TargetParser/Host.cpp but it doesn't solve issue #3 and it doesn't work on macOS completely.
// Example of feature detection on Apple can be found in
// __init_cpu_features_resolver in compiler-rt/lib/builtins/cpu_model/aarch64/fmv/apple.inc.

// To avoid introducing complex and error-prone code into ISPC, let's rely on the LLVM target parser to provide the
// default features for a particular CPU.
static std::vector<llvm::StringRef> lGetARMTargetFeatures(Arch arch, const std::string &cpu) {
    Assert(arch == Arch::arm || arch == Arch::aarch64);
    std::vector<llvm::StringRef> targetFeatures;

    // Keep the features for custom_linux unchanged
    if (g->target_os == TargetOS::custom_linux) {
        if (arch == Arch::arm) {
            targetFeatures = {"+crypto", "+fp-armv8", "+neon", "+sha2"};
        } else {
            targetFeatures = {"+aes", "+crc", "+crypto", "+fp-armv8", "+neon", "+sha2"};
        }
    } else {
        // Get features for the requested CPU
        if (arch == Arch::arm) {
            llvm::ARM::ArchKind archKind = llvm::ARM::parseCPUArch(cpu);
            if (archKind == llvm::ARM::ArchKind::INVALID) {
                Error(SourcePos(), "Invalid CPU name for ARM architecture: %s", cpu.c_str());
                return {};
            }

            // Get extension and FPU features
            std::vector<llvm::StringRef> allFeatures;
            // Process extension features
            llvm::ARM::getExtensionFeatures(llvm::ARM::getDefaultExtensions(cpu, archKind), allFeatures);
            // Process FPU features
            llvm::ARM::getFPUFeatures(llvm::ARM::getDefaultFPU(cpu, archKind), allFeatures);

            // Map to track features and their StringRefs
            std::map<std::string, llvm::StringRef> featureMap;

            // Process all features, prioritizing enabled (+) features
            for (const auto &feature : allFeatures) {
                if (!feature.empty() && (feature[0] == '+' || feature[0] == '-')) {
                    std::string name = feature.substr(1).str();
                    bool enabled = (feature[0] == '+');

                    // If feature is enabled or not in map yet, update the map
                    if (enabled || featureMap.find(name) == featureMap.end()) {
                        featureMap[name] = feature;
                    }
                }
            }

            targetFeatures.reserve(featureMap.size());

            for (const auto &[name, feature] : featureMap) {
                targetFeatures.push_back(feature);
            }

        } else if (arch == Arch::aarch64) {
            std::optional<llvm::AArch64::CpuInfo> cpuInfo = llvm::AArch64::parseCpu(cpu);
            if (!cpuInfo) {
                Error(SourcePos(), "Invalid CPU name for AArch64 architecture: %s", cpu.c_str());
                return {};
            }
            using CpuExtensionsType = llvm::AArch64::ExtensionBitset;
#if ISPC_LLVM_VERSION >= ISPC_LLVM_23_0
            // LLVM 23 removed CpuInfo::getImpliedExtensions(); access the
            // DefaultExtensions field directly (llvm/llvm-project#206422).
            CpuExtensionsType cpuExtensions = cpuInfo->DefaultExtensions;
#else
            CpuExtensionsType cpuExtensions = cpuInfo->getImpliedExtensions();
#endif
            llvm::AArch64::getExtensionFeatures(cpuExtensions, targetFeatures);
        } else {
            UNREACHABLE();
        }
    }
    // Sort them for easier testing
    std::sort(targetFeatures.begin(), targetFeatures.end());
    return targetFeatures;
}

// Check if a specific feature is supported
static bool lIsARMFeatureSupported(const std::string &feature, const std::vector<llvm::StringRef> &featureList) {
    std::string featureEnabled = "+" + feature;
    std::string featureDisabled = "-" + feature;

    bool isSupported = false;

    // Check if the explicitly enabled feature exists and the explicitly disabled feature does not
    for (const auto &f : featureList) {
        if (f == featureEnabled) {
            isSupported = true; // Feature is supported
        }
        if (f == featureDisabled) {
            return false; // Feature is explicitly not supported
        }
    }

    return isSupported;
}

#if defined(ISPC_HOST_IS_ARM) || defined(ISPC_HOST_IS_AARCH64)
// Get target features for the host ARM CPU
// Check what CPU we are and then extract features for this cpu from LLVM
// llvm::sys::getHostCPUName() detects cpu perfectly across platforms
static std::vector<llvm::StringRef> lGetTargetFeaturesForARMHost(Arch arch) {
    // Get the name of the host CPU)
    std::string hostCPU = llvm::sys::getHostCPUName().str();

    // Call lGetARMTargetFeatures to obtain the features for the specified architecture and host CPU.
    return lGetARMTargetFeatures(arch, hostCPU);
}

// Get the host ARM system ISA
static ISPCTarget lGetARMSystemISA() {
#if defined(ISPC_HOST_IS_AARCH64)
    Arch arch = Arch::aarch64;
#elif defined(ISPC_HOST_IS_ARM)
    Arch arch = Arch::arm;
#else
#error
#endif
    std::vector<llvm::StringRef> features = lGetTargetFeaturesForARMHost(arch);

    if (lIsARMFeatureSupported("sve", features)) {
        return ISPCTarget::neon_i32x4; // TODO: Return SVE target when supported
    } else if (lIsARMFeatureSupported("neon", features)) {
        return ISPCTarget::neon_i32x4;
    } else {
        Warning(SourcePos(), "Cannot detect ARM ISA!");
        return ISPCTarget::neon_i32x4; // Default return
    }
}
#endif
#endif // defined(ISPC_HOST_IS_ARM) || defined(ISPC_HOST_IS_AARCH64)

#if defined(ISPC_HOST_IS_X86)
static bool lHostRunsISA(Target::ISA isa);
static Target::ISA lGetBaseISA(Target::ISA isa);
#else
static std::vector<std::string> lGetHostLackedISAFeatures(Target::ISA isa);
#endif

static ISPCTarget lGetSystemISA() {
    if (g->mockHostTarget != ISPCTarget::none) {
        return g->mockHostTarget;
    }
#if defined(ISPC_HOST_IS_ARM) || defined(ISPC_HOST_IS_AARCH64)
    return lGetARMSystemISA();
#elif defined(ISPC_HOST_IS_RISCV)
#if defined(ISPC_RISCV_ENABLED)
    // The vector extension is optional, and without it the host runs the
    // generic targets.
    if (!lGetHostLackedISAFeatures(Target::RV64GCV).empty()) {
        return ISPCTarget::generic_i32x4;
    }
#endif
    return ISPCTarget::rvv_x4;
#elif defined(ISPC_HOST_IS_PPC64LE)
    return ISPCTarget::vsx_i32x4;
#elif defined(ISPC_HOST_IS_X86)
    enum Target::ISA isa = (enum Target::ISA)dispatch::get_x86_isa();
    // The CPU may lack a feature that the detection does not check, e.g.
    // AVX512VBMI, or one that LLVM needs for the ISA's, e.g. F16C for AVX-512.
    // Then the host runs the ISA that this one extends.
    while (!lHostRunsISA(isa) && lGetBaseISA(isa) != isa) {
        isa = lGetBaseISA(isa);
    }
    switch (isa) {
    case Target::ISA::SSE2:
        return ISPCTarget::sse2_i32x4;
    case Target::ISA::SSE41:
        return ISPCTarget::sse41_i32x4;
    case Target::ISA::SSE42:
        return ISPCTarget::sse4_i32x4;
    case Target::ISA::AVX:
    case Target::ISA::AVX11:
        // Ivy Bridge specific target was deprecated in ISPC, so we match it to
        // AVX target (codename Sandy Bridge).
        return ISPCTarget::avx1_i32x8;
    case Target::ISA::AVX2:
        return ISPCTarget::avx2_i32x8;
    case Target::ISA::AVX2VNNI:
        return ISPCTarget::avx2vnni_i32x8;
    case Target::ISA::KNL_AVX512:
        Error(SourcePos(), "Detected unsupported KNL ISA. Exiting.");
        exit(1);
    case Target::ISA::SKX_AVX512:
        return ISPCTarget::avx512skx_x16;
    case Target::ISA::ICL_AVX512:
        return ISPCTarget::avx512icl_x16;
    case Target::ISA::SPR_AVX512:
        return ISPCTarget::avx512spr_x16;
    case Target::ISA::GNR_AVX512:
        return ISPCTarget::avx512gnr_x16;
    case Target::ISA::NVL_AVX10_2:
#if ISPC_LLVM_VERSION >= ISPC_LLVM_22_0
        return ISPCTarget::avx10_2nvl_x8;
#else
        // NVL targets are only available under LLVM 22.0+. On older LLVM we
        // still detect NVL hardware (lGetSystemISA), but cannot emit an NVL
        // target, so fall back to ICL: NVL is a superset of ICL (full AVX-512
        // without AMX), so an ICL build runs correctly on NVL hardware.
        return ISPCTarget::avx512icl_x8;
#endif
    case Target::ISA::DMR_AVX10_2:
        return ISPCTarget::avx10_2dmr_x16;
    default:
        Error(SourcePos(), "Detected unsupported x86 ISA. Exiting.");
        exit(1);
    }
    return ISPCTarget::none;
#else
#error "Unsupported host CPU architecture."
#endif
}

#if defined(ISPC_HOST_IS_X86)
// Whether the OS has enabled APX state, or the state set by --mock-host-os-apx.
static bool lHostOSHasAPX() {
    if (g->mockHostOSAPX >= 0) {
        return g->mockHostOSAPX != 0;
    }
    return dispatch::get_x86_os_has_apx();
}

// The enabled features that the host does not have, as a "-feature" list
// sorted by name, e.g. POPCNT hidden by a hypervisor, or AVX-512 implied by
// AVX10.2 of a --cpu model newer than the host. Features that LLVM cannot
// detect on the host are kept.
static std::string lGetHostMissingFeatures(const llvm::StringSet<> &enabled) {
    auto hostFeatures = llvm::sys::getHostCPUFeatures();
    std::vector<std::string> missing;
    for (const auto &feature : enabled) {
        auto it = hostFeatures.find(feature.getKey());
        if (it != hostFeatures.end() && !it->second) {
            missing.push_back("-" + feature.getKey().str());
        }
    }
    std::sort(missing.begin(), missing.end());
    return llvm::join(missing, ",");
}
#endif

// Adds the CPU features that code of the ISA uses without a fallback: the
// instruction sets of the ISA and of the ISAs it extends, by which
// dispatch::get_x86_isa() selects an x86 ISA, BMI2, which the AVX2 and AVX-512
// builtins use (LLVM before 23 cannot lower PDEP and PEXT without it), and
// AVX512VBMI, which the Ice Lake builtins use. The other features of the CPU
// model of an x86 ISA are optional, as the target disables the ones the host
// lacks, e.g. POPCNT, FMA, F16C and RDRAND (which have fallbacks) and APX. RVV
// needs V.
static void lAddISAFeatures(Target::ISA isa, std::vector<llvm::StringRef> &features) {
#if ISPC_LLVM_VERSION >= ISPC_LLVM_22_0
    const char *avx10_2 = "avx10.2";
#else
    const char *avx10_2 = "avx10.2-512";
#endif
    switch (isa) {
    case Target::SSE2:
        features.insert(features.end(), {"sse2"});
        break;
    case Target::SSE41:
        lAddISAFeatures(Target::SSE2, features);
        features.insert(features.end(), {"sse3", "ssse3", "sse4.1"});
        break;
    case Target::SSE42:
        lAddISAFeatures(Target::SSE41, features);
        features.insert(features.end(), {"sse4.2"});
        break;
    case Target::AVX:
    case Target::AVX11:
        lAddISAFeatures(Target::SSE42, features);
        features.insert(features.end(), {"avx"});
        break;
    case Target::AVX2:
        lAddISAFeatures(Target::AVX, features);
        features.insert(features.end(), {"avx2", "bmi2"});
        break;
    case Target::AVX2VNNI:
        lAddISAFeatures(Target::AVX2, features);
        features.insert(features.end(), {"avxvnni"});
        break;
    case Target::SKX_AVX512:
        lAddISAFeatures(Target::AVX2, features);
        features.insert(features.end(), {"avx512f", "avx512cd", "avx512dq", "avx512bw", "avx512vl"});
        break;
    case Target::ICL_AVX512:
        lAddISAFeatures(Target::SKX_AVX512, features);
        features.insert(features.end(), {"avx512vnni", "avx512vbmi", "avx512vbmi2", "avx512bitalg", "avx512vpopcntdq"});
        break;
    case Target::SPR_AVX512:
        lAddISAFeatures(Target::ICL_AVX512, features);
        features.insert(features.end(), {"avxvnni", "avx512bf16", "avx512fp16", "amx-tile", "amx-int8", "amx-bf16"});
        break;
    case Target::GNR_AVX512:
        lAddISAFeatures(Target::SPR_AVX512, features);
        features.insert(features.end(), {"amx-fp16", "prefetchi"});
        break;
    case Target::NVL_AVX10_2:
        lAddISAFeatures(Target::ICL_AVX512, features);
        features.insert(features.end(),
                        {avx10_2, "avx512fp16", "avxvnniint8", "avxvnniint16", "avxifma", "avxneconvert", "cmpccxadd"});
        break;
    case Target::DMR_AVX10_2:
        lAddISAFeatures(Target::GNR_AVX512, features);
        lAddISAFeatures(Target::NVL_AVX10_2, features);
        features.insert(features.end(), {"amx-complex"});
        break;
#ifdef ISPC_RISCV_ENABLED
    case Target::RV64GCV:
        features.insert(features.end(), {"v"});
        break;
#endif
    default:
        break;
    }
}

// The features that code of the ISA uses without a fallback and that are not
// available, sorted by name.
static std::vector<std::string> lGetMissingISAFeatures(Target::ISA isa, const llvm::StringSet<> &available) {
    std::vector<llvm::StringRef> required;
    lAddISAFeatures(isa, required);
    std::vector<std::string> missing;
    for (llvm::StringRef feature : required) {
        if (!available.contains(feature)) {
            missing.push_back(feature.str());
        }
    }
    std::sort(missing.begin(), missing.end());
    missing.erase(std::unique(missing.begin(), missing.end()), missing.end());
    return missing;
}

#if defined(ISPC_HOST_IS_X86)
// The ISA that the x86 ISA extends, or the ISA itself for SSE2 and the ISAs
// that are not x86.
static Target::ISA lGetBaseISA(Target::ISA isa) {
    switch (isa) {
    case Target::SSE41:
        return Target::SSE2;
    case Target::SSE42:
        return Target::SSE41;
    case Target::AVX:
        return Target::SSE42;
    case Target::AVX11:
    case Target::AVX2:
        return Target::AVX;
    case Target::AVX2VNNI:
    case Target::SKX_AVX512:
        return Target::AVX2;
    case Target::ICL_AVX512:
        return Target::SKX_AVX512;
    case Target::SPR_AVX512:
    case Target::NVL_AVX10_2:
        return Target::ICL_AVX512;
    case Target::GNR_AVX512:
        return Target::SPR_AVX512;
    case Target::DMR_AVX10_2:
        return Target::GNR_AVX512;
    default:
        return isa;
    }
}

// The features of a mocked host: those of its ISA.
static llvm::StringSet<> lGetMockHostFeatures() {
    std::vector<llvm::StringRef> features;
    lAddISAFeatures(Target::TargetToISA(g->mockHostTarget), features);
    llvm::StringSet<> available;
    for (llvm::StringRef feature : features) {
        available.insert(feature);
    }
    return available;
}
#else
// The features that code of the ISA uses without a fallback and that the host
// does not have, sorted by name. Features that LLVM cannot detect on the host
// are taken as available.
static std::vector<std::string> lGetHostLackedISAFeatures(Target::ISA isa) {
    std::vector<llvm::StringRef> required;
    lAddISAFeatures(isa, required);
    auto hostFeatures = llvm::sys::getHostCPUFeatures();
    llvm::StringSet<> available;
    for (llvm::StringRef feature : required) {
        auto it = hostFeatures.find(feature);
        if (it == hostFeatures.end() || it->second) {
            available.insert(feature);
        }
    }
    return lGetMissingISAFeatures(isa, available);
}
#endif

// The features of the host as a "+feature,-feature" list, as ORC's
// JITTargetMachineBuilder::detectHost() gets them.
static std::string lGetHostFeatureString() {
    std::vector<std::string> features;
    for (const auto &feature : llvm::sys::getHostCPUFeatures()) {
        features.push_back((feature.getValue() ? "+" : "-") + feature.getKey().str());
    }
    std::sort(features.begin(), features.end());
    return llvm::join(features, ",");
}

// Whether code for the target triple can run in a process of the host triple.
// ARM and Thumb code interwork, so they are compatible if their byte order
// matches. The OS must match, as the builtins are selected for it: Android is
// a Linux environment of its own, and macOS has two OS names (darwin, macosx).
static bool lIsJitCompatibleTriple(const llvm::Triple &target, const llvm::Triple &host) {
    bool archOK = target.getArch() == host.getArch();
    if ((target.isARM() || target.isThumb()) && (host.isARM() || host.isThumb())) {
        archOK = target.isLittleEndian() == host.isLittleEndian();
    }
    bool osOK = target.getOS() == host.getOS() || (target.isMacOSX() && host.isMacOSX());
    return archOK && osOK && target.isAndroid() == host.isAndroid();
}

// The features that the backend enables for the CPU and the feature string,
// including the implied ones, e.g. AVX-512 for AVX10.2.
static llvm::StringSet<> lGetEnabledFeatures(const llvm::Target *target, const llvm::Triple &triple,
                                             const std::string &cpu, const std::string &features) {
#if ISPC_LLVM_VERSION >= ISPC_LLVM_22_0
    std::unique_ptr<llvm::MCSubtargetInfo> sti(target->createMCSubtargetInfo(triple, cpu, features));
#else
    std::unique_ptr<llvm::MCSubtargetInfo> sti(target->createMCSubtargetInfo(triple.str(), cpu, features));
#endif
    llvm::StringSet<> enabled;
    for (const llvm::SubtargetFeatureKV &feature : sti->getAllProcessorFeatures()) {
        if (sti->getFeatureBits().test(feature.Value)) {
#if ISPC_LLVM_VERSION >= ISPC_LLVM_23_0
            enabled.insert(feature.key());
#else
            enabled.insert(feature.Key);
#endif
        }
    }
    return enabled;
}

#if defined(ISPC_HOST_IS_X86)
// Disables in the feature string the enabled features that the host does not
// have, even if the CPU model implies them, and returns the features that stay
// enabled. LLVM also disables the features that need a disabled one, e.g.
// AVX-512 without F16C.
static llvm::StringSet<> lRestrictToHost(const llvm::Target *target, const llvm::Triple &triple, const std::string &cpu,
                                         std::string &features) {
    llvm::StringSet<> enabled = lGetEnabledFeatures(target, triple, cpu, features);
    std::string missing = lGetHostMissingFeatures(enabled);
    if (missing.empty()) {
        return enabled;
    }
    features = features.empty() ? missing : features + "," + missing;
    return lGetEnabledFeatures(target, triple, cpu, features);
}

// Whether the host has the features that code of the x86 ISA needs, once the
// ones it lacks are disabled.
static bool lHostRunsISA(Target::ISA isa) {
    std::vector<llvm::StringRef> required;
    lAddISAFeatures(isa, required);
    const llvm::Target *target = nullptr;
    for (const llvm::Target &t : llvm::TargetRegistry::targets()) {
        if (llvm::StringRef(t.getName()) == "x86-64") {
            target = &t;
        }
    }
    if (required.empty() || !target) {
        return true;
    }
    std::string features = "+" + llvm::join(required, ",+");
    llvm::StringSet<> enabled = lRestrictToHost(target, llvm::Triple(llvm::sys::getProcessTriple()), "", features);
    return lGetMissingISAFeatures(isa, enabled).empty();
}
#endif

// x86 capabilities that need a feature which the detection of the host ISA
// does not check. They hold only if the backend enables the feature.
static const std::pair<TargetCapability, const char *> lX86FeatureCapabilities[] = {
    {TargetCapability::Rand, "rdrnd"},       {TargetCapability::HalfConverts, "f16c"},
    {TargetCapability::AmxTile, "amx-tile"}, {TargetCapability::AmxInt8, "amx-int8"},
    {TargetCapability::AmxBf16, "amx-bf16"}, {TargetCapability::AmxFp16, "amx-fp16"},
};

static bool lIsTargetValidforArch(ISPCTarget target, Arch arch) {
    bool ret = true;
    // If target name starts with sse or avx, has to be x86 or x86-64.
    if (ISPCTargetIsX86(target)) {
        if (arch != Arch::x86_64 && arch != Arch::x86) {
            ret = false;
        }
    } else if (ISPCTargetIsNeon(target)) {
        if (arch != Arch::arm && arch != Arch::aarch64) {
            ret = false;
        }
    } else if (ISPCTargetIsVSX(target)) {
        if (arch != Arch::ppc64le) {
            ret = false;
        }
    } else if (ISPCTargetIsGen(target)) {
        if (arch != Arch::xe64) {
            ret = false;
        }
    }

    return ret;
}
typedef enum {
    // Special value, indicates that no CPU is present.
    CPU_None = 0,

    // A generic 64-bit specific x86 processor model which tries to be good
    // for modern chips without enabling instruction set encodings past the
    // basic SSE2 and 64-bit ones
    CPU_x86_64 = 1,

    // Early Atom CPU. Supports SSSE3.
    CPU_Bonnell,

    // Generic Core2-like. Supports SSSE3. Isn`t quite compatible with Bonnell,
    // but for ISPC the difference is negligible; ISPC doesn`t make use of it.
    CPU_Core2,

    // Core2 Solo/Duo/Quad/Extreme. Supports SSE 4.1 (but not 4.2).
    CPU_Penryn,

    // Late Core2-like. Supports SSE 4.2 + POPCNT/LZCNT.
    CPU_Nehalem,

    // CPU in PS4/Xbox One.
    CPU_PS4,

    // Sandy Bridge. Supports AVX 1.
    CPU_SandyBridge,

    // Ivy Bridge. Supports AVX 1 + RDRAND.
    CPU_IvyBridge,

    // Haswell. Supports AVX 2.
    CPU_Haswell,

    // Broadwell. Supports AVX 2 + ADX/RDSEED/SMAP.
    CPU_Broadwell,

    // Skylake. AVX2.
    CPU_Skylake,

    // Skylake Xeon.
    // Supports AVX-512F: All the key AVX-512 features: masking, broadcast... ;
    //          AVX-512CDI: Conflict Detection;
    //          AVX-512VL: Vector Length Orthogonality;
    //          AVX-512DQ: New HPC ISA (vs AVX512F);
    //          AVX-512BW: Byte and Word Support.
    CPU_SKX,

    // Icelake client
    CPU_ICL,

    // Late Atom-like design. Supports SSE 4.2 + POPCNT/LZCNT.
    CPU_Silvermont,

    CPU_ICX,
    CPU_TGL,
    CPU_ADL,
    CPU_MTL,
    CPU_SPR,
    CPU_GNR,
    CPU_ARL,
    CPU_LNL,
    CPU_DMR,
#if ISPC_LLVM_VERSION >= ISPC_LLVM_22_0
    CPU_NVL,
#endif
    // Zen1 to Zen6
    CPU_ZNVER1,
    CPU_ZNVER2,
    CPU_ZNVER3,
    CPU_ZNVER4,
    CPU_ZNVER5,
#if ISPC_LLVM_VERSION >= ISPC_LLVM_23_0
    CPU_ZNVER6,
#endif

// FIXME: LLVM supports a ton of different ARM CPU variants--not just
// listed below.  We should be able to handle any of them that also
// have NEON support.
#ifdef ISPC_ARM_ENABLED
    // ARM Cortex A35, A53, A57. Supports Armv8-A.
    CPU_CortexA35,
    CPU_CortexA53,
    CPU_CortexA57,

    // ARM Cortex A55, A78. Supports dotprod and fullfp16.
    CPU_CortexA55,
    CPU_CortexA78,

    // ARM Cortex A510, A520. Supports Armv9-A + SVE/SVE2.
    CPU_CortexA510,
    CPU_CortexA520,
    // Apple CPUs.
    CPU_AppleA7,
    CPU_AppleA10,
    CPU_AppleA11,
    CPU_AppleA12,
    CPU_AppleA13,
    CPU_AppleA14,
    CPU_AppleA15,
    CPU_AppleA16,
    CPU_AppleA17,
#endif
#ifdef ISPC_RISCV_ENABLED
    // Not a real CPU, but a special identifier representing -march=rv64gcv:
    // RV64GCV = RV64 base + G (General: IMAFD extensions) + C (Compressed) + V (Vector extension 1.0)
    // Used as default for rvv-x4 target when no specific CPU is provided
    CPU_Generic_RV64GCV,
    CPU_SpacemiT_X60,
#endif // ISPC_RISCV_ENABLED
#ifdef ISPC_PPC64_ENABLED
    CPU_PPC64LE_Pwr8,
#endif
#ifdef ISPC_XE_ENABLED
    GPU_TGLLP,
    GPU_ACM_G10,
    GPU_ACM_G11,
    GPU_ACM_G12,
    GPU_PVC,
    GPU_MTL_U,
    GPU_MTL_H,
    GPU_BMG_G21,
    GPU_LNL_M,
#endif
    sizeofDeviceType
} DeviceType;

// X86 intrinsic to feature mapping for intrinsics that need special validation
// (includes AMX, VNNI, and other x86 intrinsics that don't follow simple name mapping)
std::unordered_map<std::string, std::string> X86IntrinsicToFeature = {
    // amxtile
    {"ldtilecfg", "amxtile"},
    {"sttilecfg", "amxtile"},
    {"tilerelease", "amxtile"},
    {"tilezero", "amxtile"},
    {"tileloadd64", "amxtile"},
    {"tileloaddt164", "amxtile"},
    {"tilestored64", "amxtile"},
    // amxfp16
    {"tdpfp16ps", "amxfp16"},
    // amxint8
    {"tdpbssd", "amxint8"},
    {"tdpbsud", "amxint8"},
    {"tdpbusd", "amxint8"},
    {"tdpbuud", "amxint8"},
    // VNNI (llvm.x86.avx512.vpdp*) - these work with both avx512_vnni and avx_vnni
    {"vpdpbusd", "avx512_vnni"},
    {"vpdpbusds", "avx512_vnni"},
    {"vpdpwssd", "avx512_vnni"},
    {"vpdpwssds", "avx512_vnni"},
    // AVX-512 extensions that Skylake Server does not have (llvm.x86.avx512.*)
    {"pmultishift", "avx512_vbmi"},
    {"permvar.qi", "avx512_vbmi"},
    {"vpermi2var.qi", "avx512_vbmi"},
    {"vpmadd52h", "avx512_ifma"},
    {"vpmadd52l", "avx512_ifma"},
    {"vpshufbitqmb", "avx512_bitalg"},
    {"vp2intersect", "avx512_vp2intersect"}};

// The LLVM name of a feature in X86IntrinsicToFeature or of the prefix of an
// x86 intrinsic, or nullptr for an unknown one, whose intrinsics are rejected.
// The intrinsics are verified against the features that the backend enables
// for the target.
static const char *lGetLLVMX86FeatureName(const std::string &feature) {
    static const std::unordered_map<std::string, const char *> names = {
        {"mmx", "mmx"},
        {"sse", "sse"},
        {"sse2", "sse2"},
        {"ssse3", "ssse3"},
        {"sse41", "sse4.1"},
        {"sse42", "sse4.2"},
        {"avx", "avx"},
        {"avx2", "avx2"},
        {"avx512", "avx512f"},
        {"avx512_vnni", "avx512vnni"},
        {"avx512_vbmi", "avx512vbmi"},
        {"avx512_ifma", "avx512ifma"},
        {"avx512_bitalg", "avx512bitalg"},
        {"avx512_vp2intersect", "avx512vp2intersect"},
        {"avx_vnni", "avxvnni"},
        {"avx512fp16", "avx512fp16"},
#if ISPC_LLVM_VERSION >= ISPC_LLVM_22_0
        {"avx10", "avx10.1"},
#else
        {"avx10", "avx10.1-512"},
#endif
        {"amxtile", "amx-tile"},
        {"amxint8", "amx-int8"},
        {"amxfp16", "amx-fp16"},
    };
    auto it = names.find(feature);
    return it != names.end() ? it->second : nullptr;
}

class AllCPUs {
  private:
    std::vector<std::vector<std::string>> names;
    std::vector<std::set<DeviceType>> compat;

    std::set<DeviceType> Set(int type, ...) {
        std::set<DeviceType> retn;
        va_list args;

        retn.insert((DeviceType)type);
        va_start(args, type);
        while ((type = va_arg(args, int)) != CPU_None) {
            retn.insert((DeviceType)type);
        }
        va_end(args);

        return retn;
    }

  public:
    AllCPUs() {
        names = std::vector<std::vector<std::string>>(sizeofDeviceType);
        compat = std::vector<std::set<DeviceType>>(sizeofDeviceType);

        names[CPU_None].push_back("");

        names[CPU_x86_64].push_back("x86-64");

        names[CPU_Bonnell].push_back("atom");
        names[CPU_Bonnell].push_back("bonnell");

        names[CPU_Core2].push_back("core2");

        names[CPU_Penryn].push_back("penryn");

        names[CPU_Silvermont].push_back("slm");
        names[CPU_Silvermont].push_back("silvermont");

        names[CPU_Nehalem].push_back("corei7");
        names[CPU_Nehalem].push_back("nehalem");

        names[CPU_PS4].push_back("btver2");
        names[CPU_PS4].push_back("ps4");

        names[CPU_SandyBridge].push_back("corei7-avx");
        names[CPU_SandyBridge].push_back("sandybridge");

        names[CPU_IvyBridge].push_back("core-avx-i");
        names[CPU_IvyBridge].push_back("ivybridge");

        names[CPU_Haswell].push_back("core-avx2");
        names[CPU_Haswell].push_back("haswell");

        names[CPU_Broadwell].push_back("broadwell");

        names[CPU_Skylake].push_back("skylake");

        names[CPU_SKX].push_back("skx");

        names[CPU_ICL].push_back("icelake-client");
        names[CPU_ICL].push_back("icl");

        names[CPU_ICX].push_back("icelake-server");
        names[CPU_ICX].push_back("icx");
        names[CPU_TGL].push_back("tigerlake");
        names[CPU_TGL].push_back("tgl");
        names[CPU_ADL].push_back("alderlake");
        names[CPU_ADL].push_back("adl");
        names[CPU_MTL].push_back("meteorlake");
        names[CPU_MTL].push_back("mtl");
        names[CPU_SPR].push_back("sapphirerapids");
        names[CPU_SPR].push_back("spr");
        names[CPU_GNR].push_back("graniterapids");
        names[CPU_GNR].push_back("gnr");
        names[CPU_ARL].push_back("arrowlake");
        names[CPU_ARL].push_back("arl");
        names[CPU_LNL].push_back("lunarlake");
        names[CPU_LNL].push_back("lnl");
        names[CPU_DMR].push_back("diamondrapids");
        names[CPU_DMR].push_back("dmr");
#if ISPC_LLVM_VERSION >= ISPC_LLVM_22_0
        names[CPU_NVL].push_back("novalake");
        names[CPU_NVL].push_back("nvl");
#endif
        names[CPU_ZNVER1].push_back("znver1");
        names[CPU_ZNVER2].push_back("znver2");
        names[CPU_ZNVER2].push_back("ps5");
        names[CPU_ZNVER3].push_back("znver3");
        names[CPU_ZNVER4].push_back("znver4");
        names[CPU_ZNVER5].push_back("znver5");
#if ISPC_LLVM_VERSION >= ISPC_LLVM_23_0
        names[CPU_ZNVER6].push_back("znver6");
#endif

#ifdef ISPC_ARM_ENABLED
        names[CPU_CortexA35].push_back("cortex-a35");
        names[CPU_CortexA53].push_back("cortex-a53");
        names[CPU_CortexA57].push_back("cortex-a57");
        names[CPU_CortexA55].push_back("cortex-a55");
        names[CPU_CortexA78].push_back("cortex-a78");
        names[CPU_CortexA510].push_back("cortex-a510");
        names[CPU_CortexA520].push_back("cortex-a520");
        names[CPU_AppleA7].push_back("apple-a7");
        names[CPU_AppleA10].push_back("apple-a10");
        names[CPU_AppleA11].push_back("apple-a11");
        names[CPU_AppleA12].push_back("apple-a12");
        names[CPU_AppleA13].push_back("apple-a13");
        names[CPU_AppleA14].push_back("apple-a14");
        names[CPU_AppleA15].push_back("apple-a15");
        names[CPU_AppleA16].push_back("apple-a16");
        names[CPU_AppleA17].push_back("apple-a17");
#endif

#ifdef ISPC_RISCV_ENABLED
        names[CPU_Generic_RV64GCV].push_back("generic-rv64gcv");
        names[CPU_SpacemiT_X60].push_back("spacemit-x60");
#endif // ISPC_RISCV_ENABLED

#ifdef ISPC_PPC64_ENABLED
        names[CPU_PPC64LE_Pwr8].push_back("pwr8");
#endif

#ifdef ISPC_XE_ENABLED
        names[GPU_TGLLP].push_back("tgllp");
        names[GPU_TGLLP].push_back("dg1");
        // ACM 512EU version
        names[GPU_ACM_G10].push_back("acm-g10");
        // ACM 128EU version
        names[GPU_ACM_G11].push_back("acm-g11");
        // ACM 256EU version
        names[GPU_ACM_G12].push_back("acm-g12");
        names[GPU_PVC].push_back("pvc");
        names[GPU_MTL_U].push_back("mtl-u");
        names[GPU_MTL_H].push_back("mtl-h");
        names[GPU_BMG_G21].push_back("bmg-g21");
        names[GPU_LNL_M].push_back("lnl-m");
#endif

        Assert(names.size() == sizeofDeviceType);

        compat[CPU_Silvermont] =
            Set(CPU_x86_64, CPU_Bonnell, CPU_Penryn, CPU_Core2, CPU_Nehalem, CPU_Silvermont, CPU_None);

        compat[CPU_SKX] = Set(CPU_SKX, CPU_x86_64, CPU_Bonnell, CPU_Penryn, CPU_Core2, CPU_Nehalem, CPU_Silvermont,
                              CPU_SandyBridge, CPU_IvyBridge, CPU_Haswell, CPU_Broadwell, CPU_Skylake, CPU_None);
        compat[CPU_SPR] = Set(CPU_SPR, CPU_x86_64, CPU_Bonnell, CPU_Penryn, CPU_Core2, CPU_Nehalem, CPU_Silvermont,
                              CPU_SandyBridge, CPU_IvyBridge, CPU_Haswell, CPU_Broadwell, CPU_Skylake, CPU_SKX, CPU_ICL,
                              CPU_ICX, CPU_TGL, CPU_ADL, CPU_None);
        compat[CPU_GNR] = Set(CPU_GNR, CPU_x86_64, CPU_Bonnell, CPU_Penryn, CPU_Core2, CPU_Nehalem, CPU_Silvermont,
                              CPU_SandyBridge, CPU_IvyBridge, CPU_Haswell, CPU_Broadwell, CPU_Skylake, CPU_SKX, CPU_ICL,
                              CPU_ICX, CPU_TGL, CPU_ADL, CPU_SPR, CPU_None);
        compat[CPU_DMR] = Set(CPU_DMR, CPU_x86_64, CPU_Bonnell, CPU_Penryn, CPU_Core2, CPU_Nehalem, CPU_Silvermont,
                              CPU_SandyBridge, CPU_IvyBridge, CPU_Haswell, CPU_Broadwell, CPU_Skylake, CPU_SKX, CPU_ICL,
                              CPU_ICX, CPU_TGL, CPU_ADL, CPU_SPR, CPU_GNR, CPU_None);
        compat[CPU_MTL] =
            Set(CPU_MTL, CPU_x86_64, CPU_Bonnell, CPU_Penryn, CPU_Core2, CPU_Nehalem, CPU_Silvermont, CPU_SandyBridge,
                CPU_IvyBridge, CPU_Haswell, CPU_Broadwell, CPU_Skylake, CPU_ADL, CPU_None);
        compat[CPU_ADL] = Set(CPU_ADL, CPU_x86_64, CPU_Bonnell, CPU_Penryn, CPU_Core2, CPU_Nehalem, CPU_Silvermont,
                              CPU_SandyBridge, CPU_IvyBridge, CPU_Haswell, CPU_Broadwell, CPU_Skylake, CPU_None);
        compat[CPU_ARL] =
            Set(CPU_ARL, CPU_x86_64, CPU_Bonnell, CPU_Penryn, CPU_Core2, CPU_Nehalem, CPU_Silvermont, CPU_SandyBridge,
                CPU_IvyBridge, CPU_Haswell, CPU_Broadwell, CPU_Skylake, CPU_ADL, CPU_LNL, CPU_None);
        compat[CPU_LNL] =
            Set(CPU_LNL, CPU_x86_64, CPU_Bonnell, CPU_Penryn, CPU_Core2, CPU_Nehalem, CPU_Silvermont, CPU_SandyBridge,
                CPU_IvyBridge, CPU_Haswell, CPU_Broadwell, CPU_Skylake, CPU_ADL, CPU_ARL, CPU_None);
#if ISPC_LLVM_VERSION >= ISPC_LLVM_22_0
        // NVL has full AVX-512 but no AMX, so it is backward-compatible with the
        // non-AMX AVX-512 CPUs (SKX, ICL, ICX, TGL) and the client lineage, but
        // not with the AMX-capable server CPUs (SPR, GNR, DMR).
        compat[CPU_NVL] = Set(CPU_NVL, CPU_x86_64, CPU_Bonnell, CPU_Penryn, CPU_Core2, CPU_Nehalem, CPU_Silvermont,
                              CPU_SandyBridge, CPU_IvyBridge, CPU_Haswell, CPU_Broadwell, CPU_Skylake, CPU_SKX, CPU_ICL,
                              CPU_ICX, CPU_TGL, CPU_ADL, CPU_ARL, CPU_LNL, CPU_None);
#endif
        compat[CPU_TGL] =
            Set(CPU_TGL, CPU_x86_64, CPU_Bonnell, CPU_Penryn, CPU_Core2, CPU_Nehalem, CPU_Silvermont, CPU_SandyBridge,
                CPU_IvyBridge, CPU_Haswell, CPU_Broadwell, CPU_Skylake, CPU_SKX, CPU_ICL, CPU_ICX, CPU_None);
        compat[CPU_ICX] =
            Set(CPU_ICX, CPU_x86_64, CPU_Bonnell, CPU_Penryn, CPU_Core2, CPU_Nehalem, CPU_Silvermont, CPU_SandyBridge,
                CPU_IvyBridge, CPU_Haswell, CPU_Broadwell, CPU_Skylake, CPU_SKX, CPU_ICL, CPU_None);

        compat[CPU_ICL] =
            Set(CPU_ICL, CPU_x86_64, CPU_Bonnell, CPU_Penryn, CPU_Core2, CPU_Nehalem, CPU_Silvermont, CPU_SandyBridge,
                CPU_IvyBridge, CPU_Haswell, CPU_Broadwell, CPU_Skylake, CPU_SKX, CPU_None);
        compat[CPU_ZNVER1] =
            Set(CPU_x86_64, CPU_Bonnell, CPU_Penryn, CPU_Core2, CPU_Nehalem, CPU_Silvermont, CPU_SandyBridge,
                CPU_IvyBridge, CPU_Haswell, CPU_Broadwell, CPU_Skylake, CPU_ZNVER1, CPU_None);
        compat[CPU_ZNVER2] =
            Set(CPU_x86_64, CPU_Bonnell, CPU_Penryn, CPU_Core2, CPU_Nehalem, CPU_Silvermont, CPU_SandyBridge,
                CPU_IvyBridge, CPU_Haswell, CPU_Broadwell, CPU_Skylake, CPU_ZNVER1, CPU_ZNVER2, CPU_None);
        compat[CPU_ZNVER3] =
            Set(CPU_x86_64, CPU_Bonnell, CPU_Penryn, CPU_Core2, CPU_Nehalem, CPU_Silvermont, CPU_SandyBridge,
                CPU_IvyBridge, CPU_Haswell, CPU_Broadwell, CPU_Skylake, CPU_ZNVER1, CPU_ZNVER2, CPU_ZNVER3, CPU_None);
        compat[CPU_ZNVER4] = Set(CPU_x86_64, CPU_Bonnell, CPU_Penryn, CPU_Core2, CPU_Nehalem, CPU_Silvermont,
                                 CPU_SandyBridge, CPU_IvyBridge, CPU_Haswell, CPU_Broadwell, CPU_Skylake, CPU_SKX,
                                 CPU_ICL, CPU_ZNVER1, CPU_ZNVER2, CPU_ZNVER3, CPU_ZNVER4, CPU_None);
        compat[CPU_ZNVER5] =
            Set(CPU_x86_64, CPU_Bonnell, CPU_Penryn, CPU_Core2, CPU_Nehalem, CPU_Silvermont, CPU_SandyBridge,
                CPU_IvyBridge, CPU_Haswell, CPU_Broadwell, CPU_Skylake, CPU_SKX, CPU_ICL, CPU_ICX, CPU_TGL, CPU_ZNVER1,
                CPU_ZNVER2, CPU_ZNVER3, CPU_ZNVER4, CPU_ZNVER5, CPU_None);
#if ISPC_LLVM_VERSION >= ISPC_LLVM_23_0
        compat[CPU_ZNVER6] =
            Set(CPU_x86_64, CPU_Bonnell, CPU_Penryn, CPU_Core2, CPU_Nehalem, CPU_Silvermont, CPU_SandyBridge,
                CPU_IvyBridge, CPU_Haswell, CPU_Broadwell, CPU_Skylake, CPU_SKX, CPU_ICL, CPU_ICX, CPU_TGL, CPU_ZNVER1,
                CPU_ZNVER2, CPU_ZNVER3, CPU_ZNVER4, CPU_ZNVER5, CPU_ZNVER6, CPU_None);
#endif
        compat[CPU_Skylake] = Set(CPU_x86_64, CPU_Bonnell, CPU_Penryn, CPU_Core2, CPU_Nehalem, CPU_Silvermont,
                                  CPU_SandyBridge, CPU_IvyBridge, CPU_Haswell, CPU_Broadwell, CPU_Skylake, CPU_None);
        compat[CPU_Broadwell] = Set(CPU_x86_64, CPU_Bonnell, CPU_Penryn, CPU_Core2, CPU_Nehalem, CPU_Silvermont,
                                    CPU_SandyBridge, CPU_IvyBridge, CPU_Haswell, CPU_Broadwell, CPU_Skylake, CPU_None);
        compat[CPU_Haswell] = Set(CPU_x86_64, CPU_Bonnell, CPU_Penryn, CPU_Core2, CPU_Nehalem, CPU_Silvermont,
                                  CPU_SandyBridge, CPU_IvyBridge, CPU_Haswell, CPU_Broadwell, CPU_Skylake, CPU_None);
        compat[CPU_IvyBridge] = Set(CPU_x86_64, CPU_Bonnell, CPU_Penryn, CPU_Core2, CPU_Nehalem, CPU_Silvermont,
                                    CPU_SandyBridge, CPU_IvyBridge, CPU_None);
        compat[CPU_SandyBridge] =
            Set(CPU_x86_64, CPU_Bonnell, CPU_Penryn, CPU_Core2, CPU_Nehalem, CPU_Silvermont, CPU_SandyBridge, CPU_None);
        compat[CPU_PS4] = Set(CPU_x86_64, CPU_Bonnell, CPU_Penryn, CPU_Core2, CPU_Nehalem, CPU_Silvermont,
                              CPU_SandyBridge, CPU_PS4, CPU_None);
        compat[CPU_Nehalem] =
            Set(CPU_x86_64, CPU_Bonnell, CPU_Penryn, CPU_Core2, CPU_Nehalem, CPU_Silvermont, CPU_None);
        compat[CPU_Penryn] = Set(CPU_x86_64, CPU_Bonnell, CPU_Penryn, CPU_Core2, CPU_Nehalem, CPU_Silvermont, CPU_None);
        compat[CPU_Core2] = Set(CPU_x86_64, CPU_Bonnell, CPU_Core2, CPU_None);
        compat[CPU_Bonnell] = Set(CPU_x86_64, CPU_Bonnell, CPU_Core2, CPU_None);

        compat[CPU_x86_64] = Set(CPU_x86_64, CPU_None);

#ifdef ISPC_ARM_ENABLED
        compat[CPU_CortexA35] = Set(CPU_CortexA35, CPU_None);
        compat[CPU_CortexA53] = Set(CPU_CortexA53, CPU_None);
        compat[CPU_CortexA57] = Set(CPU_CortexA57, CPU_None);
        compat[CPU_CortexA55] = Set(CPU_CortexA55, CPU_None);
        compat[CPU_CortexA78] = Set(CPU_CortexA78, CPU_None);
        compat[CPU_CortexA510] = Set(CPU_CortexA510, CPU_None);
        compat[CPU_CortexA520] = Set(CPU_CortexA520, CPU_None);
        compat[CPU_AppleA7] = Set(CPU_AppleA7, CPU_None);
        compat[CPU_AppleA10] = Set(CPU_AppleA10, CPU_None);
        compat[CPU_AppleA11] = Set(CPU_AppleA11, CPU_None);
        compat[CPU_AppleA12] = Set(CPU_AppleA12, CPU_None);
        compat[CPU_AppleA13] = Set(CPU_AppleA13, CPU_None);
        compat[CPU_AppleA14] = Set(CPU_AppleA14, CPU_None);
        compat[CPU_AppleA15] = Set(CPU_AppleA15, CPU_None);
        compat[CPU_AppleA16] = Set(CPU_AppleA16, CPU_None);
        compat[CPU_AppleA17] = Set(CPU_AppleA17, CPU_None);
#endif

#ifdef ISPC_RISCV_ENABLED
        compat[CPU_Generic_RV64GCV] = Set(CPU_Generic_RV64GCV, CPU_None);
        compat[CPU_SpacemiT_X60] = Set(CPU_SpacemiT_X60, CPU_Generic_RV64GCV, CPU_None);
#endif // ISPC_RISCV_ENABLED

#ifdef ISPC_PPC64_ENABLED
        compat[CPU_PPC64LE_Pwr8] = Set(CPU_PPC64LE_Pwr8, CPU_None);
#endif

#ifdef ISPC_XE_ENABLED
        compat[GPU_TGLLP] = Set(GPU_TGLLP, CPU_None);
        compat[GPU_ACM_G10] = Set(GPU_ACM_G10, GPU_ACM_G11, GPU_ACM_G12, GPU_TGLLP, CPU_None);
        compat[GPU_ACM_G11] = Set(GPU_ACM_G10, GPU_ACM_G11, GPU_ACM_G12, GPU_TGLLP, CPU_None);
        compat[GPU_ACM_G12] = Set(GPU_ACM_G10, GPU_ACM_G11, GPU_ACM_G12, GPU_TGLLP, CPU_None);
        compat[GPU_PVC] = Set(GPU_PVC, CPU_None);
        compat[GPU_MTL_U] =
            Set(GPU_MTL_U, GPU_MTL_H, GPU_ACM_G10, GPU_ACM_G11, GPU_ACM_G12, GPU_ACM_G11, GPU_TGLLP, CPU_None);
        compat[GPU_MTL_H] =
            Set(GPU_MTL_U, GPU_MTL_H, GPU_ACM_G10, GPU_ACM_G11, GPU_ACM_G12, GPU_ACM_G11, GPU_TGLLP, CPU_None);
        compat[GPU_BMG_G21] =
            Set(GPU_BMG_G21, GPU_MTL_U, GPU_MTL_H, GPU_ACM_G10, GPU_ACM_G11, GPU_ACM_G12, GPU_TGLLP, CPU_None);
        compat[GPU_LNL_M] =
            Set(GPU_LNL_M, GPU_MTL_U, GPU_MTL_H, GPU_ACM_G10, GPU_ACM_G11, GPU_ACM_G12, GPU_TGLLP, CPU_None);
#endif
    }

    std::string HumanReadableListOfNames() {
        std::stringstream CPUs;
        for (int i = CPU_x86_64; i < sizeofDeviceType; i++) {
            CPUs << names[i][0];
            if (names[i].size() > 1) {
                CPUs << " (synonyms: " << names[i][1];
                for (int j = 2, je = names[i].size(); j < je; j++) {
                    CPUs << ", " << names[i][j];
                }
                CPUs << ")";
            }
            if (i < sizeofDeviceType - 1) {
                CPUs << ", ";
            }
        }
        return CPUs.str();
    }

    std::string &GetDefaultNameFromType(DeviceType type) {
        Assert((type >= CPU_None) && (type < sizeofDeviceType));
        return names[type][0];
    }

    DeviceType GetTypeFromName(std::string name) {
        DeviceType retn = CPU_None;

        for (int i = 1; (retn == CPU_None) && (i < sizeofDeviceType); i++) {
            for (int j = 0, je = names[i].size(); (retn == CPU_None) && (j < je); j++) {
                if (!name.compare(names[i][j])) {
                    retn = (DeviceType)i;
                }
            }
        }
        return retn;
    }

    bool BackwardCompatible(DeviceType what, DeviceType with) {
        Assert((what > CPU_None) && (what < sizeofDeviceType));
        Assert((with > CPU_None) && (with < sizeofDeviceType));
        return compat[what].find(with) != compat[what].end();
    }
};

void lPrintTargetInfo(const std::string &proc_unit_type, const std::string &triple, const std::string &proc_unit,
                      const std::string &feature) {
    printf("Target Triple: %s\n", triple.c_str());
    printf("Target %s: %s\n", proc_unit_type.c_str(), proc_unit.c_str());
    printf("Target Feature String: %s\n", feature.c_str());
}

Arch lGetArchFromTarget(ISPCTarget target) {
#ifdef ISPC_ARM_ENABLED
    if (ISPCTargetIsNeon(target)) {
#if defined(__arm__)
        return Arch::arm;
#else
        return Arch::aarch64;
#endif
    }
#endif
#ifdef ISPC_RISCV_ENABLED
    if (ISPCTargetIsRiscV(target)) {
        return Arch::riscv64;
    }
#endif
#ifdef ISPC_PPC64_ENABLED
    if (ISPCTargetIsVSX(target)) {
        return Arch::ppc64le;
    }
#endif
#if ISPC_XE_ENABLED
    if (ISPCTargetIsGen(target)) {
        return Arch::xe64;
    } else
#endif
    {
        return Arch::x86_64;
    }
}

#if defined(ISPC_ARM_ENABLED)
// Get the ARM device type for requested architecture
DeviceType lGetARMDeviceType(Arch arch) {
    // Cross-compilation?
    if (g->target_os != GetHostOS()) {
        switch (g->target_os) {
        case TargetOS::ios:
            return DeviceType::CPU_AppleA7;
        case TargetOS::macos:
            // Open source LLVM doesn't have definition for M1 CPU, so use iPhone CPU compatible with M1.
            return DeviceType::CPU_AppleA14;
        case TargetOS::linux:
            return DeviceType::CPU_CortexA35;
        default:
            return DeviceType::CPU_CortexA35;
        }
    }

#if defined(ISPC_HOST_IS_ARM) || defined(ISPC_HOST_IS_AARCH64)
    // lGetTargetFeaturesForARMHost calls llvm::sys::getHostCPUName(), which
    // returns the CPU name that we can directly pass to the backend. However,
    // this CPU might not be explicitly supported by ISPC. Therefore, let's
    // retrieve the features for the detected CPU and determine which CPU
    // definition supported by ISPC matches it best.
    // To get the features for future ARM CPUs, either run clang++ -mcpu=<device> and look
    // for the feature string or check llvm/lib/Target/AArch64/AArch64.td
    std::vector<llvm::StringRef> featureString = lGetTargetFeaturesForARMHost(arch);
#if defined(ISPC_HOST_IS_LINUX) || defined(ISPC_HOST_IS_WINDOWS)
    // ARMv8-A (cortex-a35, cortex-a53, cortex-a57) - have the same features
    bool a53 = lIsARMFeatureSupported("neon", featureString) && lIsARMFeatureSupported("fp-armv8", featureString) &&
               lIsARMFeatureSupported("aes", featureString) && lIsARMFeatureSupported("sha2", featureString) &&
               lIsARMFeatureSupported("crc", featureString);
    // ARMv8.2-A (cortex-a55, cortex-a78) - have the same features
    bool a55 = a53 && lIsARMFeatureSupported("dotprod", featureString) &&
               lIsARMFeatureSupported("fullfp16", featureString) && lIsARMFeatureSupported("lse", featureString) &&
               lIsARMFeatureSupported("rcpc", featureString);
    // ARMv9-A (cortex-a510, cortex-a520) - have the same computational features.
    // Doesn't have "+aes" and "+sha2", so construct feature list from scratch.
    bool a510 = lIsARMFeatureSupported("neon", featureString) && lIsARMFeatureSupported("crc", featureString) &&
                lIsARMFeatureSupported("dotprod", featureString) && lIsARMFeatureSupported("fp-armv8", featureString) &&
                lIsARMFeatureSupported("fullfp16", featureString) && lIsARMFeatureSupported("lse", featureString) &&
                lIsARMFeatureSupported("rcpc", featureString) && lIsARMFeatureSupported("sve", featureString) &&
                lIsARMFeatureSupported("sve2", featureString) && lIsARMFeatureSupported("i8mm", featureString) &&
                lIsARMFeatureSupported("fp16fml", featureString);
    if (a510) {
        return DeviceType::CPU_CortexA510;
    } else if (a55) {
        return DeviceType::CPU_CortexA55;
    } else if (a53) {
        return DeviceType::CPU_CortexA53;
    } else {
        return DeviceType::CPU_CortexA35;
    }
#elif defined(ISPC_HOST_IS_APPLE)
    bool apple_a7 = lIsARMFeatureSupported("neon", featureString) && lIsARMFeatureSupported("aes", featureString) &&
                    lIsARMFeatureSupported("sha2", featureString) && lIsARMFeatureSupported("fp-armv8", featureString);
    bool apple_a10 = apple_a7 && lIsARMFeatureSupported("crc", featureString);
    bool apple_a11 =
        apple_a10 && lIsARMFeatureSupported("lse", featureString) && lIsARMFeatureSupported("fullfp16", featureString);
    bool apple_a12 = apple_a11 && lIsARMFeatureSupported("rcpc", featureString);
    bool apple_a13 = apple_a12 && lIsARMFeatureSupported("dotprod", featureString) &&
                     lIsARMFeatureSupported("sha3", featureString) && lIsARMFeatureSupported("fp16fml", featureString);
    bool apple_a14 = apple_a13; // Apple A14 features are the same as A13
    bool apple_a15 =
        apple_a14 && lIsARMFeatureSupported("bf16", featureString) && lIsARMFeatureSupported("i8mm", featureString);
    bool apple_a16 = apple_a15; // Apple A16 and A17 features are the same as A15
    // Return the highest supported Apple device type
    if (apple_a15 || apple_a16) {
        return DeviceType::CPU_AppleA16;
    } else if (apple_a13 || apple_a14) {
        return DeviceType::CPU_AppleA14;
    } else if (apple_a12) {
        return DeviceType::CPU_AppleA12;
    } else if (apple_a11) {
        return DeviceType::CPU_AppleA11;
    } else if (apple_a10) {
        return DeviceType::CPU_AppleA10;
    } else {
        return DeviceType::CPU_AppleA7;
    }
#endif // defined(ISPC_HOST_IS_LINUX) || defined(ISPC_HOST_IS_WINDOWS)
#endif // (ISPC_HOST_IS_ARM) || defined(ISPC_HOST_IS_AARCH64)
    return DeviceType::CPU_CortexA35;
}
#endif

Target::Target(Arch arch, const char *cpu, ISPCTarget ispc_target, PICLevel picLevel, MCModel code_model,
               bool printTarget, const JitHost *jitHost)
    : m_target(nullptr), m_targetMachine(nullptr), m_forJit(jitHost != nullptr), m_dataLayout(nullptr), m_valid(false),
      m_ispc_target(ispc_target), m_isa(SSE2), m_arch(Arch::none), m_is32Bit(true), m_cpu(""), m_attributes(""),
      m_tf_attributes(nullptr), m_nativeVectorWidth(-1), m_nativeVectorAlignment(-1), m_dataTypeWidth(-1),
      m_vectorWidth(-1), m_picLevel(picLevel), m_codeModel(code_model), m_maskingIsFree(false), m_maskBitCount(-1),
      m_capabilities(), m_hasGather(false), m_hasScatter(false), m_disabledAPX(g->opt.disableAPX), m_warnings(0) {
    // Set Fp64Support to true by default
    setCapability(TargetCapability::Fp64Support, true);
    DeviceType CPUID = CPU_None, CPUfromISA = CPU_None;
    AllCPUs a;
    std::string featuresString;
    // Whether the target is detected from the host system.
    bool hostRequested = m_ispc_target == ISPCTarget::host || (m_ispc_target == ISPCTarget::none && !cpu);
    // Whether the code runs on this host: the target is detected from it, or
    // the JIT runs the code in this process.
    bool runsOnHost = hostRequested || m_forJit;

    if (cpu) {
        CPUID = a.GetTypeFromName(cpu);
        if (CPUID == CPU_None) {
            Error(SourcePos(),
                  "Error: Device type \"%s\" unknown. Supported"
                  " devices: %s.",
                  cpu, a.HumanReadableListOfNames().c_str());
            return;
        }
    }

    if (m_ispc_target == ISPCTarget::none) {
        // If a CPU was specified explicitly, try to pick the best
        // possible ISA based on that.
        switch (CPUID) {
        case CPU_None: {
            // No CPU and no ISA, so use system info to figure out
            // what this CPU supports.
            m_ispc_target = lGetSystemISA();
            std::string target_string = ISPCTargetToString(m_ispc_target);
            Warning(SourcePos(),
                    "No --target specified on command-line."
                    " Using default system target \"%s\".",
                    target_string.c_str());
            break;
        }

#ifdef ISPC_ARM_ENABLED
        case CPU_CortexA35:
        case CPU_CortexA53:
        case CPU_CortexA57:
        case CPU_CortexA55:
        case CPU_CortexA78:
        case CPU_CortexA510:
        case CPU_CortexA520:
        case CPU_AppleA7:
        case CPU_AppleA10:
        case CPU_AppleA11:
        case CPU_AppleA12:
        case CPU_AppleA13:
        case CPU_AppleA14:
        case CPU_AppleA15:
        case CPU_AppleA16:
        case CPU_AppleA17:
            m_ispc_target = ISPCTarget::neon_i32x4;
            break;
#endif

#ifdef ISPC_RISCV_ENABLED
        case CPU_Generic_RV64GCV:
        case CPU_SpacemiT_X60:
            m_ispc_target = ISPCTarget::rvv_x4;
            break;
#endif // ISPC_RISCV_ENABLED

#ifdef ISPC_PPC64_ENABLED
        case CPU_PPC64LE_Pwr8:
            m_ispc_target = ISPCTarget::vsx_i32x4;
            break;
#endif

#ifdef ISPC_XE_ENABLED
        case GPU_TGLLP:
            m_ispc_target = ISPCTarget::xelp_x16;
            break;
        case GPU_ACM_G10:
        case GPU_ACM_G11:
        case GPU_ACM_G12:
            m_ispc_target = ISPCTarget::xehpg_x16;
            break;
        case GPU_PVC:
            m_ispc_target = ISPCTarget::xehpc_x16;
            break;
        case GPU_MTL_U:
        case GPU_MTL_H:
            m_ispc_target = ISPCTarget::xelpg_x16;
            break;
        case GPU_BMG_G21:
            m_ispc_target = ISPCTarget::xe2hpg_x16;
            break;
        case GPU_LNL_M:
            m_ispc_target = ISPCTarget::xe2lpg_x16;
            break;
#endif

        case CPU_SPR:
            m_ispc_target = ISPCTarget::avx512spr_x16;
            break;

        case CPU_GNR:
            m_ispc_target = ISPCTarget::avx512gnr_x16;
            break;

        case CPU_ZNVER4:
        case CPU_ZNVER5:
#if ISPC_LLVM_VERSION >= ISPC_LLVM_23_0
        case CPU_ZNVER6:
#endif
        case CPU_TGL:
        case CPU_ICX:
        case CPU_ICL:
            m_ispc_target = ISPCTarget::avx512icl_x16;
            break;

        case CPU_SKX:
            m_ispc_target = ISPCTarget::avx512skx_x16;
            break;

        case CPU_ADL:
        case CPU_MTL:
        case CPU_ARL:
        case CPU_LNL:
            m_ispc_target = ISPCTarget::avx2vnni_i32x8;
            break;
        case CPU_DMR:
            m_ispc_target = ISPCTarget::avx10_2dmr_x16;
            break;
#if ISPC_LLVM_VERSION >= ISPC_LLVM_22_0
        case CPU_NVL:
            m_ispc_target = ISPCTarget::avx10_2nvl_x8;
            break;
#endif
        case CPU_ZNVER1:
        case CPU_ZNVER2:
        case CPU_ZNVER3:
        case CPU_Skylake:
        case CPU_Broadwell:
        case CPU_Haswell:
            m_ispc_target = ISPCTarget::avx2_i32x8;
            break;

        case CPU_IvyBridge:
        case CPU_SandyBridge:
            m_ispc_target = ISPCTarget::avx1_i32x8;
            break;

        case CPU_Penryn:
            m_ispc_target = ISPCTarget::sse41_i32x4;
            break;

        case CPU_Nehalem:
        case CPU_Silvermont:
            m_ispc_target = ISPCTarget::sse4_i32x4;
            break;

        case CPU_PS4:
            m_ispc_target = ISPCTarget::avx1_i32x4;
            break;

        default:
            m_ispc_target = ISPCTarget::sse2_i32x4;
            break;
        }
        if (CPUID != CPU_None) {
            std::string target_string = ISPCTargetToString(m_ispc_target);
            Warning(SourcePos(),
                    "No --target specified on command-line."
                    " Using ISA \"%s\" based on specified device \"%s\".",
                    target_string.c_str(), cpu);
        }
    }

    if (m_ispc_target == ISPCTarget::host) {
        m_ispc_target = lGetSystemISA();
    }

#if defined(ISPC_HOST_IS_X86)
    // Disable APX for code that runs on the host if the OS does not support it.
    if (runsOnHost && ISPCTargetIsApxCapable(m_ispc_target) && !lHostOSHasAPX()) {
        m_disabledAPX |= Opt::APX_all;
    }
#else
    (void)runsOnHost;
#endif

    if (arch == Arch::none) {
        arch = lGetArchFromTarget(m_ispc_target);
#if defined(ISPC_HOST_IS_RISCV)
        // A generic target detected from the host is for the host.
        if (hostRequested && ISPCTargetIsGeneric(m_ispc_target)) {
            arch = Arch::riscv64;
        }
#endif
    }

    bool error = false;
    // Make sure the target architecture is a known one; print an error
    // with the valid ones otherwise.
    for (llvm::TargetRegistry::iterator iter = llvm::TargetRegistry::targets().begin();
         iter != llvm::TargetRegistry::targets().end(); ++iter) {
        if (ArchToString(arch) == iter->getName()) {
            this->m_target = &*iter;
            break;
        }
    }
    // For Xe target we do not need to create target/targetMachine
    if (this->m_target == nullptr && !ISPCTargetIsGen(m_ispc_target)) {
        std::string error_message;
        error_message = "Invalid architecture \"";
        error_message += ArchToString(arch);
        error_message += "\"\nOptions: ";
        llvm::TargetRegistry::iterator iter;
        const char *separator = "";
        for (iter = llvm::TargetRegistry::targets().begin(); iter != llvm::TargetRegistry::targets().end(); ++iter) {
            error_message += separator;
            error_message += iter->getName();
            separator = ", ";
        }
        error_message += ".";
        Error(SourcePos(), "%s", error_message.c_str());
        error = true;
    } else {
        this->m_arch = arch;
    }

    // Ensure that we have a valid target/arch combination.
    if (!lIsTargetValidforArch(m_ispc_target, arch)) {
        std::string str_arch = ArchToString(arch);
        std::string target_string = ISPCTargetToString(m_ispc_target);
        Error(SourcePos(), "arch = %s and target = %s is not a valid combination.", str_arch.c_str(),
              target_string.c_str());
        return;
    }

    // FP16 support for Xe and Arm. For x86 set is individually for appropriate targets.
    if (ISPCTargetIsGen(m_ispc_target) || ISPCTargetIsNeon(m_ispc_target)) {
        setCapability(TargetCapability::Fp16Support);
    }

#ifdef ISPC_XE_ENABLED
    if ((ISPCTargetIsGen(m_ispc_target)) &&
        (CPUID == GPU_TGLLP || CPUID == GPU_ACM_G10 || CPUID == GPU_ACM_G11 || CPUID == GPU_ACM_G12)) {
        setCapability(TargetCapability::Fp64Support, false);
    }

    // In case of Xe target addressing should correspond to host addressing. Otherwise pointers will not work.
    if (arch == Arch::xe64) {
        g->opt.force32BitAddressing = false;
    }
#endif

    // Check math library
    if (g->mathLib == Globals::MathLib::Math_SVML && !ISPCTargetIsX86(m_ispc_target)) {
        Error(SourcePos(), "SVML math library is supported for x86 targets only.");
        return;
    }

    // Check default LLVM generated targets
    bool unsupported_target = false;
    switch (m_ispc_target) {
    // Generic targets are the base targets that supposed to work on all
    // hardware and serve as a baseline for implementing more specialized,
    // fine-tuned targets.
    // TODO: figure out maskingFree and hasFeatures based on arch and CPU
    case ISPCTarget::generic_i32x4:
        this->m_nativeVectorWidth = 4;
        this->m_nativeVectorAlignment = 16;
        this->m_dataTypeWidth = 32;
        this->m_vectorWidth = 4;
        this->m_maskingIsFree = false;
        this->m_maskBitCount = 32;
        break;
    case ISPCTarget::generic_i32x8:
        this->m_nativeVectorWidth = 4;
        this->m_nativeVectorAlignment = 16;
        this->m_dataTypeWidth = 32;
        this->m_vectorWidth = 8;
        this->m_maskingIsFree = false;
        this->m_maskBitCount = 32;
        break;
    case ISPCTarget::generic_i8x16:
        this->m_nativeVectorWidth = 16;
        this->m_nativeVectorAlignment = 16;
        this->m_dataTypeWidth = 8;
        this->m_vectorWidth = 16;
        this->m_maskingIsFree = false;
        this->m_maskBitCount = 8;
        break;
    case ISPCTarget::generic_i16x8:
        this->m_nativeVectorWidth = 8;
        this->m_nativeVectorAlignment = 16;
        this->m_dataTypeWidth = 16;
        this->m_vectorWidth = 8;
        this->m_maskingIsFree = false;
        this->m_maskBitCount = 16;
        break;
    case ISPCTarget::generic_i32x16:
        this->m_nativeVectorWidth = 8;
        this->m_nativeVectorAlignment = 32;
        this->m_dataTypeWidth = 32;
        this->m_vectorWidth = 16;
        this->m_maskingIsFree = false;
        this->m_maskBitCount = 32;
        break;
    case ISPCTarget::generic_i64x4:
        this->m_nativeVectorWidth = 8; /* native vector width in terms of floats */
        this->m_nativeVectorAlignment = 32;
        this->m_dataTypeWidth = 64;
        this->m_vectorWidth = 4;
        this->m_maskingIsFree = false;
        this->m_maskBitCount = 64;
        break;
    case ISPCTarget::generic_i8x32:
        this->m_nativeVectorWidth = 32;
        this->m_nativeVectorAlignment = 32;
        this->m_dataTypeWidth = 8;
        this->m_vectorWidth = 32;
        this->m_maskingIsFree = false;
        this->m_maskBitCount = 8;
        // TODO: this is a workaround for the bug in GatherCoalescePass for x32 targets.
        // see issue #3153
        this->m_hasGather = true;
        break;
    case ISPCTarget::generic_i16x16:
        this->m_nativeVectorWidth = 16;
        this->m_nativeVectorAlignment = 32;
        this->m_dataTypeWidth = 16;
        this->m_vectorWidth = 16;
        this->m_maskingIsFree = false;
        this->m_maskBitCount = 16;
        break;
    case ISPCTarget::generic_i1x4:
        this->m_nativeVectorWidth = 16;
        this->m_nativeVectorAlignment = 64;
        this->m_dataTypeWidth = 32;
        this->m_vectorWidth = 4;
        this->m_maskingIsFree = true;
        this->m_maskBitCount = 1;
        break;
    case ISPCTarget::generic_i1x8:
        this->m_nativeVectorWidth = 16;
        this->m_nativeVectorAlignment = 64;
        this->m_dataTypeWidth = 32;
        this->m_vectorWidth = 8;
        this->m_maskingIsFree = true;
        this->m_maskBitCount = 1;
        break;
    case ISPCTarget::generic_i1x16:
        this->m_nativeVectorWidth = 16;
        this->m_nativeVectorAlignment = 64;
        this->m_dataTypeWidth = 32;
        this->m_vectorWidth = 16;
        this->m_maskingIsFree = true;
        this->m_maskBitCount = 1;
        break;
    case ISPCTarget::generic_i1x32:
        this->m_nativeVectorWidth = 64;
        this->m_nativeVectorAlignment = 64;
        this->m_dataTypeWidth = 16;
        this->m_vectorWidth = 32;
        this->m_maskingIsFree = true;
        this->m_maskBitCount = 1;
        // TODO: this is a workaround for the bug in GatherCoalescePass for x32 targets.
        // see issue #3153
        this->m_hasGather = true;
        break;
    case ISPCTarget::generic_i1x64:
        this->m_nativeVectorWidth = 64;
        this->m_nativeVectorAlignment = 64;
        this->m_dataTypeWidth = 8;
        this->m_vectorWidth = 64;
        this->m_maskingIsFree = true;
        this->m_maskBitCount = 1;
        // TODO: this is a workaround for the bug in GatherCoalescePass for x32 targets.
        // see issue #3153
        this->m_hasGather = true;
        break;
    case ISPCTarget::sse2_i32x4:
        this->m_isa = Target::SSE2;
        this->m_nativeVectorWidth = 4;
        this->m_nativeVectorAlignment = 16;
        this->m_dataTypeWidth = 32;
        this->m_vectorWidth = 4;
        this->m_maskingIsFree = false;
        this->m_maskBitCount = 32;
        CPUfromISA = CPU_x86_64;
        break;
    case ISPCTarget::sse2_i32x8:
        this->m_isa = Target::SSE2;
        this->m_nativeVectorWidth = 4;
        this->m_nativeVectorAlignment = 16;
        this->m_dataTypeWidth = 32;
        this->m_vectorWidth = 8;
        this->m_maskingIsFree = false;
        this->m_maskBitCount = 32;
        CPUfromISA = CPU_x86_64;
        break;
    case ISPCTarget::sse4_i8x16:
    case ISPCTarget::sse41_i8x16:
        this->m_isa = (m_ispc_target == ISPCTarget::sse4_i8x16) ? Target::SSE42 : Target::SSE41;
        CPUfromISA = (m_ispc_target == ISPCTarget::sse4_i8x16) ? CPU_Nehalem : CPU_Penryn;
        this->m_nativeVectorWidth = 16;
        this->m_nativeVectorAlignment = 16;
        this->m_dataTypeWidth = 8;
        this->m_vectorWidth = 16;
        this->m_maskingIsFree = false;
        this->m_maskBitCount = 8;
        break;
    case ISPCTarget::sse4_i16x8:
    case ISPCTarget::sse41_i16x8:
        this->m_isa = (m_ispc_target == ISPCTarget::sse4_i16x8) ? Target::SSE42 : Target::SSE41;
        CPUfromISA = (m_ispc_target == ISPCTarget::sse4_i16x8) ? CPU_Nehalem : CPU_Penryn;
        this->m_nativeVectorWidth = 8;
        this->m_nativeVectorAlignment = 16;
        this->m_dataTypeWidth = 16;
        this->m_vectorWidth = 8;
        this->m_maskingIsFree = false;
        this->m_maskBitCount = 16;
        break;
    case ISPCTarget::sse4_i32x4:
    case ISPCTarget::sse41_i32x4:
        this->m_isa = (m_ispc_target == ISPCTarget::sse4_i32x4) ? Target::SSE42 : Target::SSE41;
        CPUfromISA = (m_ispc_target == ISPCTarget::sse4_i32x4) ? CPU_Nehalem : CPU_Penryn;
        this->m_nativeVectorWidth = 4;
        this->m_nativeVectorAlignment = 16;
        this->m_dataTypeWidth = 32;
        this->m_vectorWidth = 4;
        this->m_maskingIsFree = false;
        this->m_maskBitCount = 32;
        break;
    case ISPCTarget::sse4_i32x8:
    case ISPCTarget::sse41_i32x8:
        this->m_isa = (m_ispc_target == ISPCTarget::sse4_i32x8) ? Target::SSE42 : Target::SSE41;
        CPUfromISA = (m_ispc_target == ISPCTarget::sse4_i32x8) ? CPU_Nehalem : CPU_Penryn;
        this->m_nativeVectorWidth = 4;
        this->m_nativeVectorAlignment = 16;
        this->m_dataTypeWidth = 32;
        this->m_vectorWidth = 8;
        this->m_maskingIsFree = false;
        this->m_maskBitCount = 32;
        break;
    case ISPCTarget::avx1_i32x4:
        this->m_isa = Target::AVX;
        this->m_nativeVectorWidth = 8;
        this->m_nativeVectorAlignment = 32;
        this->m_dataTypeWidth = 32;
        this->m_vectorWidth = 4;
        this->m_maskingIsFree = false;
        this->m_maskBitCount = 32;
        CPUfromISA = CPU_SandyBridge;
        break;
    case ISPCTarget::avx1_i32x8:
        this->m_isa = Target::AVX;
        this->m_nativeVectorWidth = 8;
        this->m_nativeVectorAlignment = 32;
        this->m_dataTypeWidth = 32;
        this->m_vectorWidth = 8;
        this->m_maskingIsFree = false;
        this->m_maskBitCount = 32;
        CPUfromISA = CPU_SandyBridge;
        break;
    case ISPCTarget::avx1_i32x16:
        this->m_isa = Target::AVX;
        this->m_nativeVectorWidth = 8;
        this->m_nativeVectorAlignment = 32;
        this->m_dataTypeWidth = 32;
        this->m_vectorWidth = 16;
        this->m_maskingIsFree = false;
        this->m_maskBitCount = 32;
        CPUfromISA = CPU_SandyBridge;
        break;
    case ISPCTarget::avx1_i64x4:
        this->m_isa = Target::AVX;
        this->m_nativeVectorWidth = 8; /* native vector width in terms of floats */
        this->m_nativeVectorAlignment = 32;
        this->m_dataTypeWidth = 64;
        this->m_vectorWidth = 4;
        this->m_maskingIsFree = false;
        this->m_maskBitCount = 64;
        CPUfromISA = CPU_SandyBridge;
        break;
    case ISPCTarget::avx2_i8x32:
        this->m_isa = Target::AVX2;
        this->m_nativeVectorWidth = 32;
        this->m_nativeVectorAlignment = 32;
        this->m_dataTypeWidth = 8;
        this->m_vectorWidth = 32;
        this->m_maskingIsFree = false;
        this->m_maskBitCount = 8;
        this->m_hasGather = true;
        setCapabilities({TargetCapability::HalfConverts, TargetCapability::Rand});
        CPUfromISA = CPU_Haswell;
        break;
    case ISPCTarget::avx2_i16x16:
        this->m_isa = Target::AVX2;
        this->m_nativeVectorWidth = 16;
        this->m_nativeVectorAlignment = 32;
        this->m_dataTypeWidth = 16;
        this->m_vectorWidth = 16;
        this->m_maskingIsFree = false;
        this->m_maskBitCount = 16;
        this->m_hasGather = true;
        setCapabilities({TargetCapability::HalfConverts, TargetCapability::Rand});
        CPUfromISA = CPU_Haswell;
        break;
    case ISPCTarget::avx2_i32x4:
    case ISPCTarget::avx2vnni_i32x4:
        this->m_isa = (m_ispc_target == ISPCTarget::avx2vnni_i32x4) ? Target::AVX2VNNI : Target::AVX2;
        this->m_nativeVectorWidth = 8;
        this->m_nativeVectorAlignment = 32;
        this->m_dataTypeWidth = 32;
        this->m_vectorWidth = 4;
        this->m_maskingIsFree = false;
        this->m_maskBitCount = 32;
        this->m_hasGather = true;
        setCapabilities({TargetCapability::HalfConverts, TargetCapability::Rand});
        setCapability(TargetCapability::IntelVNNI, (m_ispc_target == ISPCTarget::avx2vnni_i32x4));
        CPUfromISA = (m_ispc_target == ISPCTarget::avx2vnni_i32x4) ? CPU_ADL : CPU_Haswell;
        break;
    case ISPCTarget::avx2_i32x8:
    case ISPCTarget::avx2vnni_i32x8:
        this->m_isa = (m_ispc_target == ISPCTarget::avx2vnni_i32x8) ? Target::AVX2VNNI : Target::AVX2;
        this->m_nativeVectorWidth = 8;
        this->m_nativeVectorAlignment = 32;
        this->m_dataTypeWidth = 32;
        this->m_vectorWidth = 8;
        this->m_maskingIsFree = false;
        this->m_maskBitCount = 32;
        this->m_hasGather = true;
        setCapabilities({TargetCapability::HalfConverts, TargetCapability::Rand});
        setCapability(TargetCapability::IntelVNNI, (m_ispc_target == ISPCTarget::avx2vnni_i32x8));
        CPUfromISA = (m_ispc_target == ISPCTarget::avx2vnni_i32x8) ? CPU_ADL : CPU_Haswell;
        break;
    case ISPCTarget::avx2_i32x16:
    case ISPCTarget::avx2vnni_i32x16:
        this->m_isa = (m_ispc_target == ISPCTarget::avx2vnni_i32x16) ? Target::AVX2VNNI : Target::AVX2;
        this->m_nativeVectorWidth = 16;
        this->m_nativeVectorAlignment = 32;
        this->m_dataTypeWidth = 32;
        this->m_vectorWidth = 16;
        this->m_maskingIsFree = false;
        this->m_maskBitCount = 32;
        this->m_hasGather = true;
        setCapabilities({TargetCapability::HalfConverts, TargetCapability::Rand});
        setCapability(TargetCapability::IntelVNNI, (m_ispc_target == ISPCTarget::avx2vnni_i32x16));
        CPUfromISA = (m_ispc_target == ISPCTarget::avx2vnni_i32x16) ? CPU_ADL : CPU_Haswell;
        break;
    case ISPCTarget::avx2_i64x4:
        this->m_isa = Target::AVX2;
        this->m_nativeVectorWidth = 8; /* native vector width in terms of floats */
        this->m_nativeVectorAlignment = 32;
        this->m_dataTypeWidth = 64;
        this->m_vectorWidth = 4;
        this->m_maskingIsFree = false;
        this->m_maskBitCount = 64;
        this->m_hasGather = true;
        setCapabilities({TargetCapability::HalfConverts, TargetCapability::Rand});
        CPUfromISA = CPU_Haswell;
        break;
    case ISPCTarget::avx512skx_x4:
    case ISPCTarget::avx512icl_x4:
        this->m_isa = (m_ispc_target == ISPCTarget::avx512icl_x4) ? Target::ICL_AVX512 : Target::SKX_AVX512;
        this->m_nativeVectorWidth = 16;
        this->m_nativeVectorAlignment = 64;
        this->m_dataTypeWidth = 32;
        this->m_vectorWidth = 4;
        this->m_maskingIsFree = true;
        this->m_maskBitCount = 1;
        this->m_hasGather = this->m_hasScatter = true;
        setCapabilities({TargetCapability::HalfConverts, TargetCapability::Rand, TargetCapability::Rsqrtd,
                         TargetCapability::Rcpd, TargetCapability::ConflictDetection});
        setCapability(TargetCapability::IntelVNNI, (m_ispc_target == ISPCTarget::avx512icl_x4));
        CPUfromISA = (m_ispc_target == ISPCTarget::avx512icl_x4) ? CPU_ICL : CPU_SKX;
        this->m_funcAttributes.push_back(std::make_pair("prefer-vector-width", "256"));
        this->m_funcAttributes.push_back(std::make_pair("min-legal-vector-width", "256"));
        break;
    case ISPCTarget::avx512skx_x8:
    case ISPCTarget::avx512skx_x8_nozmm:
    case ISPCTarget::avx512icl_x8:
        this->m_isa = (m_ispc_target == ISPCTarget::avx512icl_x8) ? Target::ICL_AVX512 : Target::SKX_AVX512;
        this->m_nativeVectorWidth = 16;
        this->m_nativeVectorAlignment = 64;
        this->m_dataTypeWidth = 32;
        this->m_vectorWidth = 8;
        this->m_maskingIsFree = true;
        this->m_maskBitCount = 1;
        this->m_hasGather = this->m_hasScatter = true;
        setCapabilities({TargetCapability::HalfConverts, TargetCapability::Rand, TargetCapability::Rsqrtd,
                         TargetCapability::Rcpd, TargetCapability::ConflictDetection});
        setCapability(TargetCapability::IntelVNNI, (m_ispc_target == ISPCTarget::avx512icl_x8));
        CPUfromISA = (m_ispc_target == ISPCTarget::avx512icl_x8) ? CPU_ICL : CPU_SKX;
        // With --opt=enable-zmm, use zmm registers, so 8-wide vectors of 64-bit types (double, int64) fit in one
        // register instead of being split across two ymm registers.
        if (TargetUsesZMM(m_ispc_target) && m_ispc_target != ISPCTarget::avx512skx_x8_nozmm) {
            this->m_funcAttributes.push_back(std::make_pair("prefer-vector-width", "512"));
            this->m_funcAttributes.push_back(std::make_pair("min-legal-vector-width", "512"));
        } else {
            this->m_funcAttributes.push_back(std::make_pair("prefer-vector-width", "256"));
            this->m_funcAttributes.push_back(std::make_pair("min-legal-vector-width", "256"));
        }
        break;
    case ISPCTarget::avx512skx_x16:
    case ISPCTarget::avx512skx_x16_nozmm:
    case ISPCTarget::avx512icl_x16:
    case ISPCTarget::avx512icl_x16_nozmm:
        this->m_isa = (m_ispc_target == ISPCTarget::avx512icl_x16 || m_ispc_target == ISPCTarget::avx512icl_x16_nozmm)
                          ? Target::ICL_AVX512
                          : Target::SKX_AVX512;
        this->m_nativeVectorWidth = 16;
        this->m_nativeVectorAlignment = 64;
        this->m_dataTypeWidth = 32;
        this->m_vectorWidth = 16;
        this->m_maskingIsFree = true;
        this->m_maskBitCount = 1;
        this->m_hasGather = this->m_hasScatter = true;
        setCapabilities({TargetCapability::HalfConverts, TargetCapability::Rand, TargetCapability::Rsqrtd,
                         TargetCapability::Rcpd, TargetCapability::ConflictDetection});
        setCapability(TargetCapability::IntelVNNI,
                      (m_ispc_target == ISPCTarget::avx512icl_x16 || m_ispc_target == ISPCTarget::avx512icl_x16_nozmm));
        CPUfromISA = (m_ispc_target == ISPCTarget::avx512icl_x16 || m_ispc_target == ISPCTarget::avx512icl_x16_nozmm)
                         ? CPU_ICL
                         : CPU_SKX;
        if (!TargetUsesZMM(m_ispc_target) || m_ispc_target == ISPCTarget::avx512skx_x16_nozmm ||
            m_ispc_target == ISPCTarget::avx512icl_x16_nozmm) {
            this->m_funcAttributes.push_back(std::make_pair("prefer-vector-width", "256"));
            this->m_funcAttributes.push_back(std::make_pair("min-legal-vector-width", "256"));
        } else {
            this->m_funcAttributes.push_back(std::make_pair("prefer-vector-width", "512"));
            this->m_funcAttributes.push_back(std::make_pair("min-legal-vector-width", "512"));
        }
        break;
    case ISPCTarget::avx512skx_x64:
    case ISPCTarget::avx512icl_x64:
        // This target is enabled only for LLVM 10.0 and later
        // because LLVM requires a number of fixes, which are
        // committed to LLVM 11.0 and can be applied to 10.0, but not
        // earlier versions.
        this->m_isa = (m_ispc_target == ISPCTarget::avx512icl_x64) ? Target::ICL_AVX512 : Target::SKX_AVX512;
        this->m_nativeVectorWidth = 64;
        this->m_nativeVectorAlignment = 64;
        this->m_dataTypeWidth = 8;
        this->m_vectorWidth = 64;
        this->m_maskingIsFree = true;
        this->m_maskBitCount = 1;
        this->m_hasGather = this->m_hasScatter = true;
        setCapabilities({TargetCapability::HalfConverts, TargetCapability::Rand, TargetCapability::ConflictDetection});
        setCapability(TargetCapability::IntelVNNI, (m_ispc_target == ISPCTarget::avx512icl_x64));
        CPUfromISA = (m_ispc_target == ISPCTarget::avx512icl_x64) ? CPU_ICL : CPU_SKX;
        break;
    case ISPCTarget::avx512skx_x32:
    case ISPCTarget::avx512icl_x32:
        // This target is enabled only for LLVM 10.0 and later
        // because LLVM requires a number of fixes, which are
        // committed to LLVM 11.0 and can be applied to 10.0, but not
        // earlier versions.
        this->m_isa = (m_ispc_target == ISPCTarget::avx512icl_x32) ? Target::ICL_AVX512 : Target::SKX_AVX512;
        this->m_nativeVectorWidth = 64;
        this->m_nativeVectorAlignment = 64;
        this->m_dataTypeWidth = 16;
        this->m_vectorWidth = 32;
        this->m_maskingIsFree = true;
        this->m_maskBitCount = 1;
        this->m_hasGather = this->m_hasScatter = true;
        setCapabilities({TargetCapability::HalfConverts, TargetCapability::Rand, TargetCapability::ConflictDetection});
        setCapability(TargetCapability::IntelVNNI, (m_ispc_target == ISPCTarget::avx512icl_x32));
        CPUfromISA = (m_ispc_target == ISPCTarget::avx512icl_x32) ? CPU_ICL : CPU_SKX;
        break;
    case ISPCTarget::avx512spr_x4:
    case ISPCTarget::avx512gnr_x4:
        this->m_isa = (m_ispc_target == ISPCTarget::avx512gnr_x4) ? Target::GNR_AVX512 : Target::SPR_AVX512;
        this->m_nativeVectorWidth = 16;
        this->m_nativeVectorAlignment = 64;
        this->m_dataTypeWidth = 32;
        this->m_vectorWidth = 4;
        this->m_maskingIsFree = true;
        this->m_maskBitCount = 1;
        this->m_hasGather = this->m_hasScatter = true;
        setCapabilities({TargetCapability::HalfConverts, TargetCapability::HalfFullSupport, TargetCapability::Rand,
                         TargetCapability::Rsqrtd, TargetCapability::Rcpd, TargetCapability::Fp16Support,
                         TargetCapability::IntelVNNI, TargetCapability::ConflictDetection, TargetCapability::AmxTile,
                         TargetCapability::AmxInt8, TargetCapability::AmxBf16});
        setCapability(TargetCapability::AmxFp16, (m_ispc_target == ISPCTarget::avx512gnr_x4));
        CPUfromISA = (m_ispc_target == ISPCTarget::avx512gnr_x4) ? CPU_GNR : CPU_SPR;
        this->m_funcAttributes.push_back(std::make_pair("prefer-vector-width", "256"));
        this->m_funcAttributes.push_back(std::make_pair("min-legal-vector-width", "256"));
        break;
    case ISPCTarget::avx512spr_x8:
    case ISPCTarget::avx512gnr_x8:
        this->m_isa = (m_ispc_target == ISPCTarget::avx512gnr_x8) ? Target::GNR_AVX512 : Target::SPR_AVX512;
        this->m_nativeVectorWidth = 16;
        this->m_nativeVectorAlignment = 64;
        this->m_dataTypeWidth = 32;
        this->m_vectorWidth = 8;
        this->m_maskingIsFree = true;
        this->m_maskBitCount = 1;
        this->m_hasGather = this->m_hasScatter = true;
        setCapabilities({TargetCapability::HalfConverts, TargetCapability::HalfFullSupport, TargetCapability::Rand,
                         TargetCapability::Rsqrtd, TargetCapability::Rcpd, TargetCapability::Fp16Support,
                         TargetCapability::IntelVNNI, TargetCapability::ConflictDetection, TargetCapability::AmxTile,
                         TargetCapability::AmxInt8, TargetCapability::AmxBf16});
        setCapability(TargetCapability::AmxFp16, (m_ispc_target == ISPCTarget::avx512gnr_x8));
        CPUfromISA = (m_ispc_target == ISPCTarget::avx512gnr_x8) ? CPU_GNR : CPU_SPR;
        // With --opt=enable-zmm, use zmm registers, so 8-wide vectors of 64-bit types (double, int64) fit in one
        // register instead of being split across two ymm registers.
        if (TargetUsesZMM(m_ispc_target)) {
            this->m_funcAttributes.push_back(std::make_pair("prefer-vector-width", "512"));
            this->m_funcAttributes.push_back(std::make_pair("min-legal-vector-width", "512"));
        } else {
            this->m_funcAttributes.push_back(std::make_pair("prefer-vector-width", "256"));
            this->m_funcAttributes.push_back(std::make_pair("min-legal-vector-width", "256"));
        }
        break;
    case ISPCTarget::avx512spr_x16:
    case ISPCTarget::avx512gnr_x16:
        this->m_isa = (m_ispc_target == ISPCTarget::avx512gnr_x16) ? Target::GNR_AVX512 : Target::SPR_AVX512;
        this->m_nativeVectorWidth = 16;
        this->m_nativeVectorAlignment = 64;
        this->m_dataTypeWidth = 32;
        this->m_vectorWidth = 16;
        this->m_maskingIsFree = true;
        this->m_maskBitCount = 1;
        this->m_hasGather = this->m_hasScatter = true;
        setCapabilities({TargetCapability::HalfConverts, TargetCapability::HalfFullSupport, TargetCapability::Rand,
                         TargetCapability::Rsqrtd, TargetCapability::Rcpd, TargetCapability::Fp16Support,
                         TargetCapability::IntelVNNI, TargetCapability::ConflictDetection, TargetCapability::AmxTile,
                         TargetCapability::AmxInt8, TargetCapability::AmxBf16});
        setCapability(TargetCapability::AmxFp16, (m_ispc_target == ISPCTarget::avx512gnr_x16));
        CPUfromISA = (m_ispc_target == ISPCTarget::avx512gnr_x16) ? CPU_GNR : CPU_SPR;
        this->m_funcAttributes.push_back(std::make_pair("prefer-vector-width", "512"));
        this->m_funcAttributes.push_back(std::make_pair("min-legal-vector-width", "512"));
        break;
    case ISPCTarget::avx512spr_x64:
    case ISPCTarget::avx512gnr_x64:
        this->m_isa = (m_ispc_target == ISPCTarget::avx512gnr_x64) ? Target::GNR_AVX512 : Target::SPR_AVX512;
        this->m_nativeVectorWidth = 64;
        this->m_nativeVectorAlignment = 64;
        this->m_dataTypeWidth = 8;
        this->m_vectorWidth = 64;
        this->m_maskingIsFree = true;
        this->m_maskBitCount = 1;
        this->m_hasGather = this->m_hasScatter = true;
        setCapabilities({TargetCapability::HalfConverts, TargetCapability::HalfFullSupport, TargetCapability::Rand,
                         TargetCapability::Fp16Support, TargetCapability::IntelVNNI,
                         TargetCapability::ConflictDetection, TargetCapability::AmxTile, TargetCapability::AmxInt8,
                         TargetCapability::AmxBf16});
        setCapability(TargetCapability::AmxFp16, (m_ispc_target == ISPCTarget::avx512gnr_x64));
        CPUfromISA = (m_ispc_target == ISPCTarget::avx512gnr_x64) ? CPU_GNR : CPU_SPR;
        break;
    case ISPCTarget::avx512spr_x32:
    case ISPCTarget::avx512gnr_x32:
        this->m_isa = (m_ispc_target == ISPCTarget::avx512gnr_x32) ? Target::GNR_AVX512 : Target::SPR_AVX512;
        this->m_nativeVectorWidth = 64;
        this->m_nativeVectorAlignment = 64;
        this->m_dataTypeWidth = 16;
        this->m_vectorWidth = 32;
        this->m_maskingIsFree = true;
        this->m_maskBitCount = 1;
        this->m_hasGather = this->m_hasScatter = true;
        setCapabilities({TargetCapability::HalfConverts, TargetCapability::HalfFullSupport, TargetCapability::Rand,
                         TargetCapability::Fp16Support, TargetCapability::IntelVNNI,
                         TargetCapability::ConflictDetection, TargetCapability::AmxTile, TargetCapability::AmxInt8,
                         TargetCapability::AmxBf16});
        setCapability(TargetCapability::AmxFp16, (m_ispc_target == ISPCTarget::avx512gnr_x32));
        CPUfromISA = (m_ispc_target == ISPCTarget::avx512gnr_x32) ? CPU_GNR : CPU_SPR;
        break;
    case ISPCTarget::avx10_2dmr_x4:
#if ISPC_LLVM_VERSION >= ISPC_LLVM_22_0
    case ISPCTarget::avx10_2nvl_x4:
#endif
        this->m_isa = (m_ispc_target == ISPCTarget::avx10_2dmr_x4) ? Target::DMR_AVX10_2 : Target::NVL_AVX10_2;
        this->m_nativeVectorWidth = 16;
        this->m_nativeVectorAlignment = 64;
        this->m_dataTypeWidth = 32;
        this->m_vectorWidth = 4;
        this->m_maskingIsFree = true;
        this->m_maskBitCount = 1;
        this->m_hasGather = this->m_hasScatter = true;
        setCapabilities({TargetCapability::HalfConverts, TargetCapability::HalfFullSupport, TargetCapability::Rand,
                         TargetCapability::Fp16Support, TargetCapability::IntelVNNI, TargetCapability::IntelVNNI_Int8,
                         TargetCapability::IntelVNNI_Int16, TargetCapability::ConflictDetection,
                         TargetCapability::Rsqrtd, TargetCapability::Rcpd});
        // DMR has AMX capabilities, NVL does not (under LLVM < 22 only DMR reaches this case).
        setCapability(TargetCapability::AmxTile, (this->m_isa == Target::DMR_AVX10_2));
        setCapability(TargetCapability::AmxInt8, (this->m_isa == Target::DMR_AVX10_2));
        setCapability(TargetCapability::AmxBf16, (this->m_isa == Target::DMR_AVX10_2));
        setCapability(TargetCapability::AmxFp16, (this->m_isa == Target::DMR_AVX10_2));
#if ISPC_LLVM_VERSION >= ISPC_LLVM_22_0
        CPUfromISA = (this->m_isa == Target::DMR_AVX10_2) ? CPU_DMR : CPU_NVL;
#else
        CPUfromISA = CPU_DMR;
#endif
        this->m_funcAttributes.push_back(std::make_pair("prefer-vector-width", "256"));
        this->m_funcAttributes.push_back(std::make_pair("min-legal-vector-width", "256"));
        break;
    case ISPCTarget::avx10_2dmr_x8:
#if ISPC_LLVM_VERSION >= ISPC_LLVM_22_0
    case ISPCTarget::avx10_2nvl_x8:
#endif
        this->m_isa = (m_ispc_target == ISPCTarget::avx10_2dmr_x8) ? Target::DMR_AVX10_2 : Target::NVL_AVX10_2;
        this->m_nativeVectorWidth = 16;
        this->m_nativeVectorAlignment = 64;
        this->m_dataTypeWidth = 32;
        this->m_vectorWidth = 8;
        this->m_maskingIsFree = true;
        this->m_maskBitCount = 1;
        this->m_hasGather = this->m_hasScatter = true;
        setCapabilities({TargetCapability::HalfConverts, TargetCapability::HalfFullSupport, TargetCapability::Rand,
                         TargetCapability::Fp16Support, TargetCapability::IntelVNNI, TargetCapability::IntelVNNI_Int8,
                         TargetCapability::IntelVNNI_Int16, TargetCapability::ConflictDetection,
                         TargetCapability::Rsqrtd, TargetCapability::Rcpd});
        // DMR has AMX capabilities, NVL does not (under LLVM < 22 only DMR reaches this case).
        setCapability(TargetCapability::AmxTile, (this->m_isa == Target::DMR_AVX10_2));
        setCapability(TargetCapability::AmxInt8, (this->m_isa == Target::DMR_AVX10_2));
        setCapability(TargetCapability::AmxBf16, (this->m_isa == Target::DMR_AVX10_2));
        setCapability(TargetCapability::AmxFp16, (this->m_isa == Target::DMR_AVX10_2));
#if ISPC_LLVM_VERSION >= ISPC_LLVM_22_0
        CPUfromISA = (this->m_isa == Target::DMR_AVX10_2) ? CPU_DMR : CPU_NVL;
#else
        CPUfromISA = CPU_DMR;
#endif
        // With --opt=enable-zmm, use zmm registers, so 8-wide vectors of 64-bit types (double, int64) fit in one
        // register instead of being split across two ymm registers.
        if (TargetUsesZMM(m_ispc_target)) {
            this->m_funcAttributes.push_back(std::make_pair("prefer-vector-width", "512"));
            this->m_funcAttributes.push_back(std::make_pair("min-legal-vector-width", "512"));
        } else {
            this->m_funcAttributes.push_back(std::make_pair("prefer-vector-width", "256"));
            this->m_funcAttributes.push_back(std::make_pair("min-legal-vector-width", "256"));
        }
        break;
    case ISPCTarget::avx10_2dmr_x16:
#if ISPC_LLVM_VERSION >= ISPC_LLVM_22_0
    case ISPCTarget::avx10_2nvl_x16:
#endif
        this->m_isa = (m_ispc_target == ISPCTarget::avx10_2dmr_x16) ? Target::DMR_AVX10_2 : Target::NVL_AVX10_2;
        this->m_nativeVectorWidth = 16;
        this->m_nativeVectorAlignment = 64;
        this->m_dataTypeWidth = 32;
        this->m_vectorWidth = 16;
        this->m_maskingIsFree = true;
        this->m_maskBitCount = 1;
        this->m_hasGather = this->m_hasScatter = true;
        setCapabilities({TargetCapability::HalfConverts, TargetCapability::HalfFullSupport, TargetCapability::Rand,
                         TargetCapability::Fp16Support, TargetCapability::IntelVNNI, TargetCapability::IntelVNNI_Int8,
                         TargetCapability::IntelVNNI_Int16, TargetCapability::ConflictDetection,
                         TargetCapability::Rsqrtd, TargetCapability::Rcpd});
        // DMR has AMX capabilities, NVL does not (under LLVM < 22 only DMR reaches this case).
        setCapability(TargetCapability::AmxTile, (this->m_isa == Target::DMR_AVX10_2));
        setCapability(TargetCapability::AmxInt8, (this->m_isa == Target::DMR_AVX10_2));
        setCapability(TargetCapability::AmxBf16, (this->m_isa == Target::DMR_AVX10_2));
        setCapability(TargetCapability::AmxFp16, (this->m_isa == Target::DMR_AVX10_2));
#if ISPC_LLVM_VERSION >= ISPC_LLVM_22_0
        CPUfromISA = (this->m_isa == Target::DMR_AVX10_2) ? CPU_DMR : CPU_NVL;
#else
        CPUfromISA = CPU_DMR;
#endif
        this->m_funcAttributes.push_back(std::make_pair("prefer-vector-width", "512"));
        this->m_funcAttributes.push_back(std::make_pair("min-legal-vector-width", "512"));
        break;
    case ISPCTarget::avx10_2dmr_x32:
#if ISPC_LLVM_VERSION >= ISPC_LLVM_22_0
    case ISPCTarget::avx10_2nvl_x32:
#endif
        this->m_isa = (m_ispc_target == ISPCTarget::avx10_2dmr_x32) ? Target::DMR_AVX10_2 : Target::NVL_AVX10_2;
        this->m_nativeVectorWidth = 64;
        this->m_nativeVectorAlignment = 64;
        this->m_dataTypeWidth = 16;
        this->m_vectorWidth = 32;
        this->m_maskingIsFree = true;
        this->m_maskBitCount = 1;
        this->m_hasGather = this->m_hasScatter = true;
        setCapabilities({TargetCapability::HalfConverts, TargetCapability::HalfFullSupport, TargetCapability::Rand,
                         TargetCapability::Fp16Support, TargetCapability::IntelVNNI, TargetCapability::IntelVNNI_Int8,
                         TargetCapability::IntelVNNI_Int16, TargetCapability::ConflictDetection});
        // DMR has AMX capabilities, NVL does not (under LLVM < 22 only DMR reaches this case).
        setCapability(TargetCapability::AmxTile, (this->m_isa == Target::DMR_AVX10_2));
        setCapability(TargetCapability::AmxInt8, (this->m_isa == Target::DMR_AVX10_2));
        setCapability(TargetCapability::AmxBf16, (this->m_isa == Target::DMR_AVX10_2));
        setCapability(TargetCapability::AmxFp16, (this->m_isa == Target::DMR_AVX10_2));
#if ISPC_LLVM_VERSION >= ISPC_LLVM_22_0
        CPUfromISA = (this->m_isa == Target::DMR_AVX10_2) ? CPU_DMR : CPU_NVL;
#else
        CPUfromISA = CPU_DMR;
#endif
        break;
    case ISPCTarget::avx10_2dmr_x64:
#if ISPC_LLVM_VERSION >= ISPC_LLVM_22_0
    case ISPCTarget::avx10_2nvl_x64:
#endif
        this->m_isa = (m_ispc_target == ISPCTarget::avx10_2dmr_x64) ? Target::DMR_AVX10_2 : Target::NVL_AVX10_2;
        this->m_nativeVectorWidth = 64;
        this->m_nativeVectorAlignment = 64;
        this->m_dataTypeWidth = 8;
        this->m_vectorWidth = 64;
        this->m_maskingIsFree = true;
        this->m_maskBitCount = 1;
        this->m_hasGather = this->m_hasScatter = true;
        setCapabilities({TargetCapability::HalfConverts, TargetCapability::HalfFullSupport, TargetCapability::Rand,
                         TargetCapability::Fp16Support, TargetCapability::IntelVNNI, TargetCapability::IntelVNNI_Int8,
                         TargetCapability::IntelVNNI_Int16, TargetCapability::ConflictDetection});
        // DMR has AMX capabilities, NVL does not (under LLVM < 22 only DMR reaches this case).
        setCapability(TargetCapability::AmxTile, (this->m_isa == Target::DMR_AVX10_2));
        setCapability(TargetCapability::AmxInt8, (this->m_isa == Target::DMR_AVX10_2));
        setCapability(TargetCapability::AmxBf16, (this->m_isa == Target::DMR_AVX10_2));
        setCapability(TargetCapability::AmxFp16, (this->m_isa == Target::DMR_AVX10_2));
#if ISPC_LLVM_VERSION >= ISPC_LLVM_22_0
        CPUfromISA = (this->m_isa == Target::DMR_AVX10_2) ? CPU_DMR : CPU_NVL;
#else
        CPUfromISA = CPU_DMR;
#endif
        break;
#if ISPC_LLVM_VERSION < ISPC_LLVM_22_0
    // For LLVM 20-21, NVL targets are not supported yet
    case ISPCTarget::avx10_2nvl_x4:
    case ISPCTarget::avx10_2nvl_x8:
    case ISPCTarget::avx10_2nvl_x16:
    case ISPCTarget::avx10_2nvl_x32:
    case ISPCTarget::avx10_2nvl_x64:
        unsupported_target = true;
        break;
#endif
#ifdef ISPC_ARM_ENABLED
    case ISPCTarget::neon_i8x16:
        this->m_isa = Target::NEON;
        this->m_nativeVectorWidth = 16;
        this->m_nativeVectorAlignment = 16;
        this->m_dataTypeWidth = 8;
        this->m_vectorWidth = 16;
        // https://github.com/ispc/ispc/issues/2052
        // AArch64 disables Coherent Control Flow optimization because of a bug in
        // LLVM aarch64 back-end that reduces the efficiency of simplifyCFG.
        // Branches added by CCF can only be removed after the back-end formed
        // fused-multiply-adds.  This reduces the quality of code as most of scalar
        // optimizations will not apply.
        // FIXME: Consider turning this optimization back on after
        // https://reviews.llvm.org/D100963 gets committed to LLVM-13.
        // This note applies to all NEON targets below.
        this->m_maskingIsFree = (arch == Arch::aarch64);
        this->m_maskBitCount = 8;
        setCapability(TargetCapability::HalfConverts); // ??
        break;
    case ISPCTarget::neon_i8x32:
        this->m_isa = Target::NEON;
        this->m_nativeVectorWidth = 32;
        this->m_nativeVectorAlignment = 32;
        this->m_dataTypeWidth = 8;
        this->m_vectorWidth = 32;
        this->m_maskingIsFree = (arch == Arch::aarch64);
        // TODO: this is a workaround for the bug in GatherCoalescePass for x32 targets.
        // see issue #3153
        this->m_hasGather = true;
        this->m_maskBitCount = 8;
        setCapability(TargetCapability::HalfConverts);
        break;
    case ISPCTarget::neon_i16x8:
        this->m_isa = Target::NEON;
        this->m_nativeVectorWidth = 8;
        this->m_nativeVectorAlignment = 16;
        this->m_dataTypeWidth = 16;
        this->m_vectorWidth = 8;
        this->m_maskingIsFree = (arch == Arch::aarch64);
        this->m_maskBitCount = 16;
        setCapability(TargetCapability::HalfConverts); // ??
        break;
    case ISPCTarget::neon_i16x16:
        this->m_isa = Target::NEON;
        this->m_nativeVectorWidth = 16;
        this->m_nativeVectorAlignment = 32;
        this->m_dataTypeWidth = 16;
        this->m_vectorWidth = 16;
        this->m_maskingIsFree = (arch == Arch::aarch64);
        this->m_maskBitCount = 16;
        setCapability(TargetCapability::HalfConverts);
        break;
    case ISPCTarget::neon_i32x4:
        this->m_isa = Target::NEON;
        this->m_nativeVectorWidth = 4;
        this->m_nativeVectorAlignment = 16;
        this->m_dataTypeWidth = 32;
        this->m_vectorWidth = 4;
        this->m_maskingIsFree = (arch == Arch::aarch64);
        this->m_maskBitCount = 32;
        setCapability(TargetCapability::HalfConverts); // ??
        // TODO: m_hasHalfFullSupport is not enabled here, as it's only supported starting from ARMv8.2 / Cortex A75
        // We nned to defferentiate ARM target with and without float16 support.
        break;
    case ISPCTarget::neon_i32x8:
        this->m_isa = Target::NEON;
        this->m_nativeVectorWidth = 4;
        this->m_nativeVectorAlignment = 16;
        this->m_dataTypeWidth = 32;
        this->m_vectorWidth = 8;
        this->m_maskingIsFree = (arch == Arch::aarch64);
        this->m_maskBitCount = 32;
        setCapability(TargetCapability::HalfConverts); // ??
        break;
#else
    case ISPCTarget::neon_i8x16:
    case ISPCTarget::neon_i8x32:
    case ISPCTarget::neon_i16x8:
    case ISPCTarget::neon_i16x16:
    case ISPCTarget::neon_i32x4:
    case ISPCTarget::neon_i32x8:
        unsupported_target = true;
        break;
#endif
#ifdef ISPC_PPC64_ENABLED
    case ISPCTarget::vsx_i8x16:
        this->m_isa = Target::VSX;
        this->m_nativeVectorWidth = 16;
        this->m_nativeVectorAlignment = 16;
        this->m_dataTypeWidth = 8;
        this->m_vectorWidth = 16;
        this->m_hasScatter = false;
        this->m_maskingIsFree = false;
        this->m_maskBitCount = 8;
        CPUfromISA = CPU_PPC64LE_Pwr8;
        break;
    case ISPCTarget::vsx_i8x32:
        this->m_isa = Target::VSX;
        this->m_nativeVectorWidth = 32;
        this->m_nativeVectorAlignment = 32;
        this->m_dataTypeWidth = 8;
        this->m_vectorWidth = 32;
        this->m_hasScatter = false;
        this->m_hasGather = true;
        this->m_maskingIsFree = false;
        this->m_maskBitCount = 8;
        CPUfromISA = CPU_PPC64LE_Pwr8;
        break;
    case ISPCTarget::vsx_i16x8:
        this->m_isa = Target::VSX;
        this->m_nativeVectorWidth = 8;
        this->m_nativeVectorAlignment = 16;
        this->m_dataTypeWidth = 16;
        this->m_vectorWidth = 8;
        this->m_hasScatter = false;
        this->m_maskingIsFree = false;
        this->m_maskBitCount = 16;
        CPUfromISA = CPU_PPC64LE_Pwr8;
        break;
    case ISPCTarget::vsx_i16x16:
        this->m_isa = Target::VSX;
        this->m_nativeVectorWidth = 16;
        this->m_nativeVectorAlignment = 32;
        this->m_dataTypeWidth = 16;
        this->m_vectorWidth = 16;
        this->m_hasScatter = false;
        this->m_maskingIsFree = false;
        this->m_maskBitCount = 16;
        CPUfromISA = CPU_PPC64LE_Pwr8;
        break;
    case ISPCTarget::vsx_i32x4:
        this->m_isa = Target::VSX;
        this->m_nativeVectorWidth = 4;
        this->m_nativeVectorAlignment = 16;
        this->m_dataTypeWidth = 32;
        this->m_vectorWidth = 4;
        this->m_hasScatter = false;
        this->m_maskingIsFree = false;
        this->m_maskBitCount = 32;
        CPUfromISA = CPU_PPC64LE_Pwr8;
        break;
    case ISPCTarget::vsx_i32x8:
        this->m_isa = Target::VSX;
        this->m_nativeVectorWidth = 4;
        this->m_nativeVectorAlignment = 16;
        this->m_dataTypeWidth = 32;
        this->m_vectorWidth = 8;
        this->m_hasScatter = false;
        this->m_maskingIsFree = false;
        this->m_maskBitCount = 32;
        CPUfromISA = CPU_PPC64LE_Pwr8;
        break;
#else
    case ISPCTarget::vsx_i8x16:
    case ISPCTarget::vsx_i8x32:
    case ISPCTarget::vsx_i16x8:
    case ISPCTarget::vsx_i16x16:
    case ISPCTarget::vsx_i32x4:
    case ISPCTarget::vsx_i32x8:
        unsupported_target = true;
        break;
#endif
#ifdef ISPC_RISCV_ENABLED
    case ISPCTarget::rvv_x4:
        this->m_isa = Target::RV64GCV;
        this->m_nativeVectorWidth = 4;
        this->m_nativeVectorAlignment = 16;
        this->m_dataTypeWidth = 32;
        this->m_vectorWidth = 4;
        this->m_hasScatter = false;
        this->m_hasGather = false;
        this->m_maskingIsFree = false;
        this->m_maskBitCount = 1;
        CPUfromISA = CPU_Generic_RV64GCV;
        break;
#else
    case ISPCTarget::rvv_x4:
        unsupported_target = true;
        break;
#endif
#ifdef ISPC_WASM_ENABLED
    case ISPCTarget::wasm_i32x4:
        this->m_isa = Target::WASM;
        this->m_nativeVectorWidth = 4;
        this->m_nativeVectorAlignment = 16;
        this->m_dataTypeWidth = 32;
        this->m_vectorWidth = 4;
        this->m_hasScatter = false;
        this->m_hasGather = false;
        this->m_maskingIsFree = false;
        this->m_maskBitCount = 32;
        break;
#else
    case ISPCTarget::wasm_i32x4:
        unsupported_target = true;
        break;
#endif
#ifdef ISPC_XE_ENABLED
    case ISPCTarget::xelp_x8:
        this->m_isa = Target::XELP;
        this->m_nativeVectorWidth = 8;
        this->m_nativeVectorAlignment = 64;
        this->m_vectorWidth = 8;
        this->m_dataTypeWidth = 32;
        this->m_hasGather = this->m_hasScatter = true;
        this->m_maskingIsFree = true;
        this->m_maskBitCount = 1;
        setCapabilities({TargetCapability::HalfConverts, TargetCapability::HalfFullSupport,
                         TargetCapability::SaturatingArithmetic, TargetCapability::Transcendentals,
                         TargetCapability::Trigonometry});
        CPUfromISA = GPU_TGLLP;
        break;
    case ISPCTarget::xelp_x16:
        this->m_isa = Target::XELP;
        this->m_nativeVectorWidth = 16;
        this->m_nativeVectorAlignment = 64;
        this->m_vectorWidth = 16;
        this->m_dataTypeWidth = 32;
        this->m_hasGather = this->m_hasScatter = true;
        this->m_maskingIsFree = true;
        this->m_maskBitCount = 1;
        setCapabilities({TargetCapability::HalfConverts, TargetCapability::HalfFullSupport,
                         TargetCapability::SaturatingArithmetic, TargetCapability::Transcendentals,
                         TargetCapability::Trigonometry});
        CPUfromISA = GPU_TGLLP;
        break;
    case ISPCTarget::xehpg_x8:
        this->m_isa = Target::XEHPG;
        this->m_nativeVectorWidth = 8;
        this->m_nativeVectorAlignment = 64;
        this->m_vectorWidth = 8;
        this->m_dataTypeWidth = 32;
        this->m_hasGather = this->m_hasScatter = true;
        this->m_maskingIsFree = true;
        this->m_maskBitCount = 1;
        setCapabilities({TargetCapability::HalfConverts, TargetCapability::HalfFullSupport,
                         TargetCapability::SaturatingArithmetic, TargetCapability::Transcendentals,
                         TargetCapability::Trigonometry, TargetCapability::XePrefetch});
        CPUfromISA = GPU_ACM_G11;
        break;
    case ISPCTarget::xehpg_x16:
        this->m_isa = Target::XEHPG;
        this->m_nativeVectorWidth = 16;
        this->m_nativeVectorAlignment = 64;
        this->m_vectorWidth = 16;
        this->m_dataTypeWidth = 32;
        this->m_hasGather = this->m_hasScatter = true;
        this->m_maskingIsFree = true;
        this->m_maskBitCount = 1;
        setCapabilities({TargetCapability::HalfConverts, TargetCapability::HalfFullSupport,
                         TargetCapability::SaturatingArithmetic, TargetCapability::Transcendentals,
                         TargetCapability::Trigonometry, TargetCapability::XePrefetch});
        CPUfromISA = GPU_ACM_G11;
        break;
    case ISPCTarget::xehpc_x16:
        this->m_isa = Target::XEHPC;
        this->m_nativeVectorWidth = 16;
        this->m_nativeVectorAlignment = 64;
        this->m_vectorWidth = 16;
        this->m_dataTypeWidth = 32;
        this->m_hasGather = this->m_hasScatter = true;
        this->m_maskingIsFree = true;
        this->m_maskBitCount = 1;
        setCapabilities({TargetCapability::HalfConverts, TargetCapability::HalfFullSupport,
                         TargetCapability::SaturatingArithmetic, TargetCapability::Transcendentals,
                         TargetCapability::Trigonometry, TargetCapability::XePrefetch});
        CPUfromISA = GPU_PVC;
        break;
    case ISPCTarget::xehpc_x32:
        this->m_isa = Target::XEHPC;
        this->m_nativeVectorWidth = 32;
        this->m_nativeVectorAlignment = 64;
        this->m_vectorWidth = 32;
        this->m_dataTypeWidth = 32;
        this->m_hasGather = this->m_hasScatter = true;
        this->m_maskingIsFree = true;
        this->m_maskBitCount = 1;
        setCapabilities({TargetCapability::HalfConverts, TargetCapability::HalfFullSupport,
                         TargetCapability::SaturatingArithmetic, TargetCapability::Transcendentals,
                         TargetCapability::Trigonometry, TargetCapability::XePrefetch});
        CPUfromISA = GPU_PVC;
        break;
    case ISPCTarget::xelpg_x8:
        this->m_isa = Target::XELPG;
        this->m_nativeVectorWidth = 8;
        this->m_nativeVectorAlignment = 64;
        this->m_vectorWidth = 8;
        this->m_dataTypeWidth = 32;
        this->m_hasGather = this->m_hasScatter = true;
        this->m_maskingIsFree = true;
        this->m_maskBitCount = 1;
        setCapabilities({TargetCapability::HalfConverts, TargetCapability::HalfFullSupport,
                         TargetCapability::SaturatingArithmetic, TargetCapability::Transcendentals,
                         TargetCapability::Trigonometry, TargetCapability::XePrefetch});
        CPUfromISA = GPU_MTL_H;
        break;
    case ISPCTarget::xelpg_x16:
        this->m_isa = Target::XELPG;
        this->m_nativeVectorWidth = 16;
        this->m_nativeVectorAlignment = 64;
        this->m_vectorWidth = 16;
        this->m_dataTypeWidth = 32;
        this->m_hasGather = this->m_hasScatter = true;
        this->m_maskingIsFree = true;
        this->m_maskBitCount = 1;
        setCapabilities({TargetCapability::HalfConverts, TargetCapability::HalfFullSupport,
                         TargetCapability::SaturatingArithmetic, TargetCapability::Transcendentals,
                         TargetCapability::Trigonometry, TargetCapability::XePrefetch});
        CPUfromISA = GPU_MTL_H;
        break;
    case ISPCTarget::xe2hpg_x16:
        this->m_isa = Target::XE2HPG;
        this->m_nativeVectorWidth = 16;
        this->m_nativeVectorAlignment = 64;
        this->m_vectorWidth = 16;
        this->m_dataTypeWidth = 32;
        this->m_hasGather = this->m_hasScatter = true;
        this->m_maskingIsFree = true;
        this->m_maskBitCount = 1;
        setCapabilities({TargetCapability::HalfConverts, TargetCapability::HalfFullSupport,
                         TargetCapability::SaturatingArithmetic, TargetCapability::Transcendentals,
                         TargetCapability::Trigonometry, TargetCapability::XePrefetch});
        CPUfromISA = GPU_BMG_G21;
        break;
    case ISPCTarget::xe2hpg_x32:
        this->m_isa = Target::XE2HPG;
        this->m_nativeVectorWidth = 32;
        this->m_nativeVectorAlignment = 64;
        this->m_vectorWidth = 32;
        this->m_dataTypeWidth = 32;
        this->m_hasGather = this->m_hasScatter = true;
        this->m_maskingIsFree = true;
        this->m_maskBitCount = 1;
        setCapabilities({TargetCapability::HalfConverts, TargetCapability::HalfFullSupport,
                         TargetCapability::SaturatingArithmetic, TargetCapability::Transcendentals,
                         TargetCapability::Trigonometry, TargetCapability::XePrefetch});
        CPUfromISA = GPU_BMG_G21;
        break;
    case ISPCTarget::xe2lpg_x16:
        this->m_isa = Target::XE2LPG;
        this->m_nativeVectorWidth = 16;
        this->m_nativeVectorAlignment = 64;
        this->m_vectorWidth = 16;
        this->m_dataTypeWidth = 32;
        this->m_hasGather = this->m_hasScatter = true;
        this->m_maskingIsFree = true;
        this->m_maskBitCount = 1;
        setCapabilities({TargetCapability::HalfConverts, TargetCapability::HalfFullSupport,
                         TargetCapability::SaturatingArithmetic, TargetCapability::Transcendentals,
                         TargetCapability::Trigonometry, TargetCapability::XePrefetch});
        CPUfromISA = GPU_LNL_M;
        break;
    case ISPCTarget::xe2lpg_x32:
        this->m_isa = Target::XE2LPG;
        this->m_nativeVectorWidth = 32;
        this->m_nativeVectorAlignment = 64;
        this->m_vectorWidth = 32;
        this->m_dataTypeWidth = 32;
        this->m_hasGather = this->m_hasScatter = true;
        this->m_maskingIsFree = true;
        this->m_maskBitCount = 1;
        setCapabilities({TargetCapability::HalfConverts, TargetCapability::HalfFullSupport,
                         TargetCapability::SaturatingArithmetic, TargetCapability::Transcendentals,
                         TargetCapability::Trigonometry, TargetCapability::XePrefetch});
        CPUfromISA = GPU_LNL_M;
        break;
#else
    case ISPCTarget::xelp_x8:
    case ISPCTarget::xelp_x16:
    case ISPCTarget::xehpg_x8:
    case ISPCTarget::xehpg_x16:
    case ISPCTarget::xehpc_x16:
    case ISPCTarget::xehpc_x32:
    case ISPCTarget::xelpg_x8:
    case ISPCTarget::xelpg_x16:
    case ISPCTarget::xe2hpg_x16:
    case ISPCTarget::xe2hpg_x32:
    case ISPCTarget::xe2lpg_x16:
    case ISPCTarget::xe2lpg_x32:
        unsupported_target = true;
        break;
#endif
    case ISPCTarget::none:
    case ISPCTarget::host:
    case ISPCTarget::error:
        unsupported_target = true;
        break;
    }

    if (unsupported_target) {
        // Hitting one of unsupported targets is internal error.
        // Proper reporting about incorrect targets is done during options parsing.
        std::string target_string = "Problem with target (" + ISPCTargetToString(m_ispc_target) + ")";
        FATAL(target_string.c_str());
    }

    // Enable ISA-dependnent warnings
    switch (this->m_isa) {
    case Target::SSE2:
    case Target::SSE41:
    case Target::SSE42:
    case Target::AVX:
        this->setWarning(PerfWarningType::CVTUIntFloat);
        this->setWarning(PerfWarningType::DIVModInt);
        this->setWarning(PerfWarningType::VariableShiftRight);
        break;
    case Target::AVX2:
    case Target::AVX2VNNI:
        this->setWarning(PerfWarningType::CVTUIntFloat);
        this->setWarning(PerfWarningType::CVTUIntFloat16);
        this->setWarning(PerfWarningType::DIVModInt);
        break;
    case Target::SKX_AVX512:
    case Target::ICL_AVX512:
    case Target::SPR_AVX512:
    case Target::GNR_AVX512:
        this->setWarning(PerfWarningType::DIVModInt);
        break;
    // TODO: Add warnings for AVX10
    default:
        // Fall through
        ;
    }

#if defined(ISPC_ARM_ENABLED)
    if (CPUID == CPU_None) {
        if (arch == Arch::arm || arch == Arch::aarch64) {
            CPUID = lGetARMDeviceType(arch);
        }
    }
#endif

    if (CPUID == CPU_None) {
        cpu = a.GetDefaultNameFromType(CPUfromISA).c_str();
        std::string cpu_string = cpu;
        if ((arch == Arch::x86_64 || arch == Arch::x86) && ISPCTargetIsGeneric(m_ispc_target) && cpu_string.empty()) {
            // If CPU is not specified and target is generic, use x86_64 as
            // default CPU for generic targets.
            // Note: It is actually possible to use older target CPUs for
            // generic targets that we don't have at the moment in CPU_ enum.
            CPUID = CPU_x86_64;
            cpu = a.GetDefaultNameFromType(CPUID).c_str();
        }
#ifdef ISPC_PPC64_ENABLED
        if (arch == Arch::ppc64le && ISPCTargetIsGeneric(m_ispc_target) && cpu_string.empty()) {
            CPUID = CPU_PPC64LE_Pwr8;
            cpu = a.GetDefaultNameFromType(CPUID).c_str();
        }
#endif
    } else {
        if ((CPUfromISA != CPU_None) && !a.BackwardCompatible(CPUID, CPUfromISA)) {
            std::string target_string = ISPCTargetToString(m_ispc_target);
            Error(SourcePos(),
                  "The requested device (%s) is incompatible"
                  " with the device required for %s target (%s)",
                  cpu, target_string.c_str(), a.GetDefaultNameFromType(CPUfromISA).c_str());
            return;
        }
        cpu = a.GetDefaultNameFromType(CPUID).c_str();
    }

    if ((m_ispc_target == ISPCTarget::generic_i32x16 || m_ispc_target == ISPCTarget::generic_i1x16 ||
         m_ispc_target == ISPCTarget::generic_i1x32 || m_ispc_target == ISPCTarget::generic_i1x64) &&
        (CPUID == CPU_SKX || CPUID == CPU_ICL || CPUID == CPU_SPR || CPUID == CPU_GNR || CPUID == CPU_DMR
#if ISPC_LLVM_VERSION >= ISPC_LLVM_22_0
         || CPUID == CPU_NVL
#endif
         )) {
        // Support --opt=disable-zmm for generic targets when CPU with avx512 support is specified.
        if (!TargetUsesZMM(m_ispc_target)) {
            this->m_funcAttributes.push_back(std::make_pair("prefer-vector-width", "256"));
            this->m_funcAttributes.push_back(std::make_pair("min-legal-vector-width", "256"));
        } else {
            this->m_funcAttributes.push_back(std::make_pair("prefer-vector-width", "512"));
            this->m_funcAttributes.push_back(std::make_pair("min-legal-vector-width", "512"));
        }
    }

    this->m_cpu = cpu;

    if (!error) {
        // Create TargetMachine. Code for the JIT runs in this process, so it
        // is generated for the process triple.
        llvm::Triple requestedTriple = getRequestedTriple();
        llvm::Triple triple = m_forJit ? jitHost->triple : requestedTriple;
        if (m_forJit && !lIsJitCompatibleTriple(requestedTriple, triple)) {
            Error(SourcePos(), "JIT compilation for \"%s\" is not supported on host \"%s\".",
                  requestedTriple.str().c_str(), triple.str().c_str());
            return;
        }

        // The last validity check to ensure that supported for this target was enabled in the build.
        if (!g->disableTargetValidation && !g->target_registry->isSupported(m_ispc_target, g->target_os, arch)) {
            std::string target_string = ISPCTargetToString(m_ispc_target);
            std::string arch_str = ArchToString(arch);
            std::string os_str = OSToString(g->target_os);
            Error(SourcePos(), "%s target for %s on %s is not supported in current build.", target_string.c_str(),
                  arch_str.c_str(), os_str.c_str());
            return;
        }

        // The JIT's relocation and code models and base TargetOptions (e.g.
        // emulated TLS) suit the memory it allocates for the code.
        std::optional<llvm::Reloc::Model> relocModel;
        std::optional<llvm::CodeModel::Model> mcModel;
        llvm::TargetOptions options;
        if (m_forJit) {
            relocModel = jitHost->relocModel;
            mcModel = jitHost->codeModel;
            options = jitHost->options;
        } else {
            if (m_picLevel == PICLevel::SmallPIC || m_picLevel == PICLevel::BigPIC) {
                relocModel = llvm::Reloc::PIC_;
            }
            switch (m_codeModel) {
            case MCModel::Small:
                mcModel = llvm::CodeModel::Small;
                break;
            case MCModel::Large:
                mcModel = llvm::CodeModel::Large;
                break;
            case ispc::MCModel::Default:
                break;
            }
        }
#if ISPC_LLVM_VERSION >= ISPC_LLVM_24_0
        // Library options (e.g. -x86-asm-syntax) parsed in ParseCommandLineArgs
        // live in g->ctx. The TargetMachine reads them from here when it is
        // created.
        options.MCOptions.LibraryOptions = &g->ctx->getLibraryOptions();
#endif
#ifdef ISPC_ARM_ENABLED
#if ISPC_LLVM_VERSION < ISPC_LLVM_24_0
        // Code for the JIT is called from this process, so it keeps the float
        // ABI of the process triple: a soft-float ARM process passes floats in
        // integer registers.
        if (!m_forJit) {
            options.FloatABIType = llvm::FloatABI::Hard;
        }
#endif
        if (arch == Arch::arm || arch == Arch::aarch64) {
            // Set the supported features for ARM target
            std::vector<llvm::StringRef> armFeatures = lGetARMTargetFeatures(arch, m_cpu);
            // Only the NEON builtins implement the dot product operations. Other targets on ARM, such as the
            // generic targets, keep the portable fallbacks.
            bool isNeon = ISPCTargetIsNeon(m_ispc_target);
            setCapability(TargetCapability::ArmDotProduct, isNeon && lIsARMFeatureSupported("dotprod", armFeatures));
            setCapability(TargetCapability::ArmI8MM, isNeon && lIsARMFeatureSupported("i8mm", armFeatures));
            featuresString = llvm::join(armFeatures, ",");
            this->m_funcAttributes.push_back(std::make_pair("target-features", featuresString));
        }
#endif
#ifdef ISPC_RISCV_ENABLED
        if (arch == Arch::riscv64) {
            // For generic-rv64gcv, use empty CPU string and specify -march=rv64gcv via LLVM features.
            // This is not a real CPU but a virtual identifier representing the RV64GCV ISA profile:
            // - RV64: 64-bit RISC-V base
            // - G: General (shorthand for IMAFD extensions):
            //   * I: Base integer instruction set
            //   * M: Integer multiplication and division
            //   * A: Atomic instructions
            //   * F: Single-precision floating-point
            //   * D: Double-precision floating-point
            // - C: Compressed instructions (16-bit instruction encoding)
            // - V: Vector extension 1.0
            if (m_cpu == "generic-rv64gcv") {
                featuresString = "+m,+a,+f,+d,+c,+v,+zvl128b";
                m_cpu = "";
            }
        }
#endif
        // VSX targets need +vsx features
        if (ISPCTargetIsVSX(m_ispc_target)) {
            featuresString = "+vsx";
        }
        // Support 'i64' and 'double' types in cm
        if (isXeTarget()) {
            featuresString += "+longlong";
        }

        // Code for the host without a CPU model (the targets for RISC-V) is
        // generated for the host CPU, like ORC does for the JIT: the ABI of the
        // process may need its features, e.g. lp64d needs D.
        if (runsOnHost && m_cpu.empty()) {
            std::string hostFeatures = jitHost ? jitHost->features : lGetHostFeatureString();
            m_cpu = jitHost ? jitHost->cpu : llvm::sys::getHostCPUName().str();
            featuresString = featuresString.empty() ? hostFeatures : hostFeatures + "," + featuresString;
        }

        // Disable the requested x86 APX sub-features. They are enabled by
        // default on APX-capable targets (e.g. avx10.2dmr, avx10.2nvl).
        if (m_disabledAPX && ISPCTargetIsX86(m_ispc_target)) {
            if (!featuresString.empty()) {
                featuresString += ",";
            }
            featuresString += Opt::APXDisableFeatureString(m_disabledAPX);
        }

#if !defined(ISPC_HOST_IS_X86)
        // Code for the host must have the features that its ISA needs, e.g. V
        // for RVV, which the target enables over the host features.
        if (runsOnHost) {
            std::vector<std::string> missing = lGetHostLackedISAFeatures(m_isa);
            if (!missing.empty()) {
                Error(SourcePos(), "Target \"%s\" needs CPU features that are not available on the host: %s.",
                      ISPCTargetToString(m_ispc_target).c_str(), llvm::join(missing, ", ").c_str());
                return;
            }
        }
#endif

        // By the backend: generic targets for x86 also get the features of
        // their CPU model.
        if (triple.isX86()) {
            llvm::StringSet<> enabled;
#if defined(ISPC_HOST_IS_X86)
            // Code for the host must not use features that the host does not
            // have, and must have the ones that its ISA needs. A mocked host
            // has no real features to check, but those of its ISA.
            if (runsOnHost && g->mockHostTarget == ISPCTarget::none) {
                enabled = lRestrictToHost(m_target, triple, m_cpu, featuresString);
            } else {
                enabled = lGetEnabledFeatures(m_target, triple, m_cpu, featuresString);
            }
            if (runsOnHost) {
                std::vector<std::string> missing = lGetMissingISAFeatures(
                    m_isa, g->mockHostTarget == ISPCTarget::none ? enabled : lGetMockHostFeatures());
                if (!missing.empty()) {
                    Error(SourcePos(), "Target \"%s\" needs CPU features that are not available on the host: %s.",
                          ISPCTargetToString(m_ispc_target).c_str(), llvm::join(missing, ", ").c_str());
                    return;
                }
            }
#else
            enabled = lGetEnabledFeatures(m_target, triple, m_cpu, featuresString);
#endif
            // The standard library then takes its fallbacks, e.g. rdrand()
            // returns false.
            for (const auto &[capability, feature] : lX86FeatureCapabilities) {
                if (!enabled.contains(feature)) {
                    setCapability(capability, false);
                }
            }
            m_x86Features = std::move(enabled);
        }

#if ISPC_LLVM_VERSION < ISPC_LLVM_24_0
        // LLVM 24 removed TargetOptions::AllowFPOpFusion; contraction is now
        // controlled only by per-instruction fast-math flags.
        if (g->opt.disableFMA == false) {
            options.AllowFPOpFusion = llvm::FPOpFusion::Fast;
        }
#endif

        if (g->functionSections) {
            options.FunctionSections = true;
        }

        // For Xe target we do not need to create target/targetMachine
        if (!isXeTarget()) {
            // Set Optimization level for llvm codegen based on Optimization level
            // requested by user via ISPC Optimization Flag. Mapping is :
            // ISPC O0 -> Codegen O0
            // ISPC O1 -> Codegen Default (-Os)
            // ISPC O2,O3,default -> Codegen O3
            CodegenOptLevel cOptLevel = CodegenOptLevel::Aggressive;
            switch (g->codegenOptLevel) {
            case Globals::CodegenOptLevel::None:
                cOptLevel = CodegenOptLevel::None;
                break;

            case Globals::CodegenOptLevel::Default:
                cOptLevel = CodegenOptLevel::Default;
                break;

            case Globals::CodegenOptLevel::Aggressive:
                cOptLevel = CodegenOptLevel::Aggressive;
                break;
            }

            options.MCOptions.AsmVerbose = true;

            // Change default version of generated DWARF.
            if (g->generateDWARFVersion) {
                options.MCOptions.DwarfVersion = g->generateDWARFVersion;
            }

            m_tmParams = {triple, m_cpu, featuresString, options, relocModel, mcModel, cOptLevel, m_forJit};
            m_targetMachine = CreateTargetMachine().release();
            Assert(m_targetMachine != nullptr);
        }
        // Initialize TargetData/DataLayout in 3 steps.
        // 1. Get default data layout first
        std::string dl_string;
        if (m_targetMachine != nullptr) {
            dl_string = m_targetMachine->createDataLayout().getStringRepresentation();
        }
        if (isXeTarget()) {
            dl_string = m_arch == Arch::xe64 ? "e-p:64:64-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:"
                                               "256-v512:512-v1024:1024-n8:16:32:64"
                                             : "e-p:32:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:"
                                               "256-v512:512-v1024:1024-n8:16:32:64";
        }

        // 2. Finally set member data
        m_dataLayout = new llvm::DataLayout(dl_string);

        // Set is32Bit
        // This indicates if we are compiling for 32 bit platform and can assume 32 bit runtime.

        this->m_is32Bit = (getDataLayout()->getPointerSize() == 4);

        // It's not necessary to set target-cpu and target-features but it's useful for debugging purposes and
        // follows LLVM behavior on ARM
        llvm::AttrBuilder *fattrBuilder = new llvm::AttrBuilder(*g->ctx);
#ifdef ISPC_ARM_ENABLED
        if (m_isa == Target::NEON) {
            fattrBuilder->addAttribute("target-cpu", this->m_cpu);
        }
#endif

        for (auto const &f_attr : m_funcAttributes) {
            fattrBuilder->addAttribute(f_attr.first, f_attr.second);
        }

        this->m_tf_attributes = fattrBuilder;

        Assert(this->m_vectorWidth <= ISPC_MAX_NVEC);
    }

    m_valid = !error;

    if (printTarget) {
        if (!isXeTarget()) {
            if (m_targetMachine) {
                lPrintTargetInfo("CPU", m_targetMachine->getTargetTriple().str(), m_targetMachine->getTargetCPU().str(),
                                 m_targetMachine->getTargetFeatureString().str());
                if (m_arch == Arch::x86_64 && ISPCTargetIsApxCapable(m_ispc_target)) {
                    unsigned int enabledAPX = getEnabledAPXFeatures();
                    std::string apxFeatures;
                    for (auto const &f : Opt::APXFeatureTable()) {
                        if (enabledAPX & f.second) {
                            apxFeatures += apxFeatures.empty() ? "" : ",";
                            apxFeatures += f.first;
                        }
                    }
                    printf("Target APX Features: %s\n", apxFeatures.empty() ? "none" : apxFeatures.c_str());
                }
            } else {
                lPrintTargetInfo("CPU", "null", "null", "null");
            }
        } else {
            lPrintTargetInfo("GPU", this->GetTriple().str(), this->getCPU(), featuresString);
        }
    }

    return;
}

Target::~Target() {
    if (m_dataLayout) {
        delete m_dataLayout;
    }
    if (m_tf_attributes) {
        delete m_tf_attributes;
    }
    if (m_targetMachine) {
        delete m_targetMachine;
    }
}

std::unique_ptr<llvm::TargetMachine> Target::CreateTargetMachine() const {
    const TargetMachineParams &p = m_tmParams;
#if defined(ISPC_ARM_ENABLED) && ISPC_LLVM_VERSION >= ISPC_LLVM_23_0
    // Workaround for an LLVM 23 AArch64 regression. Starting with LLVM
    // commit ad1a45b903b8 (#174746), optnone/-O0 functions are lowered
    // with GlobalISel instead of FastISel. The GlobalISel path
    // miscompiles float16 vector min/max and masked reductions (the
    // upper vector lanes are wrong), causing -O0 float16 functional
    // tests to fail on aarch64. Restore the previous (correct) behavior
    // by disabling "GlobalISel at opt level" via the AArch64 backend's
    // hidden option, which makes -O0 fall back to FastISel. The option
    // is consumed in the TargetMachine constructor, so it must be set
    // before createTargetMachine() below. Scoped to aarch64/arm at -O0;
    // a no-op for other targets and opt levels. Remove once the
    // upstream GlobalISel float16 lowering bug is fixed.
    if ((m_arch == Arch::aarch64 || m_arch == Arch::arm) && p.optLevel == CodegenOptLevel::None) {
        auto &optMap = llvm::cl::getRegisteredOptions();
        auto it = optMap.find("aarch64-enable-global-isel-at-O");
        if (it != optMap.end()) {
            static_cast<llvm::cl::opt<int> *>(it->second)->setValue(-1);
        }
    }
#endif
#if ISPC_LLVM_VERSION < ISPC_LLVM_24_0
    // The x86 assembly syntax is a process-global option read in the
    // TargetMachine constructor. Set it for every TargetMachine, as the
    // previous one may have been created for another library engine.
    {
        constexpr const char *asmSyntaxOpt = "x86-asm-syntax";
        auto &optMap = llvm::cl::getRegisteredOptions();
        auto it = optMap.find(asmSyntaxOpt);
        if (it != optMap.end()) {
            it->second->addOccurrence(0, asmSyntaxOpt, g->intelAsmSyntax ? "intel" : "att");
        }
    }
#endif
    // Created at the default level and then set to the requested one: some
    // backends decide on the level when they are created, e.g. AArch64 uses
    // GlobalISel at -O0.
#if ISPC_LLVM_VERSION >= ISPC_LLVM_21_0
    std::unique_ptr<llvm::TargetMachine> tm(m_target->createTargetMachine(
        p.triple, p.cpu, p.features, p.options, p.relocModel, p.codeModel, CodegenOptLevel::Default, p.jit));
#else
    std::unique_ptr<llvm::TargetMachine> tm(m_target->createTargetMachine(
        p.triple.str(), p.cpu, p.features, p.options, p.relocModel, p.codeModel, CodegenOptLevel::Default, p.jit));
#endif
    if (tm) {
        tm->setOptLevel(p.optLevel);
    }
    return tm;
}

std::unique_ptr<Target> Target::Create(Arch arch, const char *cpu, ISPCTarget target, PICLevel picLevel,
                                       MCModel codeModel, bool printTarget, const JitHost *jitHost) {
    auto ptr = std::make_unique<Target>(arch, cpu, target, picLevel, codeModel, printTarget, jitHost);
    if (!ptr->isValid()) {
        return nullptr;
    }

    // Here, we do not transfer the ownership of the target to the global
    // variable. We just set the observer pointer here.
    g->target = ptr.get();
    return ptr;
}

bool Target::checkIntrinsticSupport(llvm::StringRef name, bool isTargetIntrinsic, SourcePos pos) {
    // The name as written in the source, used in error messages.
    const std::string fullName = name.str();
    if (name.consume_front("llvm.") == false) {
        return false;
    }
    // x86 specific intrinsics are verified against the features of the target.
    // TODO: Verify the intrinsics of the other targets.
    if (name.consume_front("x86.") == true) {
        if (!ISPCTargetIsX86(m_ispc_target)) {
            Error(pos, "LLVM intrinsic \"%s\" supported only on \"x86\" target architecture.", fullName.c_str());
            return false;
        }
        // Extract the first segment (prefix/namespace) from the intrinsic name
        // E.g., "llvm.x86.avx512.vpdpbusd.256" -> "avx512"
        std::string intrinsicPrefix = name.substr(0, name.find('.')).str();
        // Whether the backend enables the feature for the target.
        auto hasFeature = [this](const std::string &feature) {
            const char *llvmFeature = lGetLLVMX86FeatureName(feature);
            return llvmFeature != nullptr && m_x86Features.contains(llvmFeature);
        };

        // Extract the second segment (actual intrinsic name), skipping "mask." or "maskz." if present
        // This is used for intrinsics that require specific CPU features beyond their prefix.
        // Examples:
        //   "avx512.vpdpbusd.256" -> "vpdpbusd" (VNNI intrinsic, requires avx512_vnni or avx_vnni)
        //   "avx512.mask.vpdpbusd.512" -> "vpdpbusd" (hypothetical masked variant)
        //   "avx512.mask.permvar.qi.128" -> "permvar" (actual masked intrinsic)
        // The name with its element type, e.g. "permvar.qi", is used for the
        // intrinsics whose feature depends on the type.
        std::string intrinsicName, typedIntrinsicName;
        if (name.size() > intrinsicPrefix.size() + 1) {
            llvm::StringRef remainder = name.substr(intrinsicPrefix.length() + 1);
            remainder.consume_front("mask.");
            remainder.consume_front("maskz.");
            intrinsicName = remainder.substr(0, remainder.find('.')).str();
            size_t typeEnd = remainder.find('.', intrinsicName.size() + 1);
            typedIntrinsicName = remainder.substr(0, typeEnd).str();
        }

        // Check if this intrinsic has special feature requirements in X86IntrinsicToFeature map
        // Try prefix first (e.g., "amx" for AMX intrinsics), then intrinsic name with its type
        // (e.g., "permvar.qi" for VBMI), then intrinsic name (e.g., "vpdpbusd" for VNNI)
        auto intrinsicIt = X86IntrinsicToFeature.find(intrinsicPrefix);
        if (intrinsicIt == X86IntrinsicToFeature.end() && !typedIntrinsicName.empty()) {
            intrinsicIt = X86IntrinsicToFeature.find(typedIntrinsicName);
        }
        if (intrinsicIt == X86IntrinsicToFeature.end() && !intrinsicName.empty()) {
            intrinsicIt = X86IntrinsicToFeature.find(intrinsicName);
        }

        // If found in map, validate the required feature
        if (intrinsicIt != X86IntrinsicToFeature.end()) {
            std::string requiredFeature = intrinsicIt->second;
            // Special case: avx512_vnni intrinsics also work with avx_vnni (AVX2-VNNI)
            if (requiredFeature == "avx512_vnni") {
                bool hasAvx512Vnni = hasFeature("avx512_vnni");
                bool hasAvxVnni = hasFeature("avx_vnni");

                if (!hasAvx512Vnni && !hasAvxVnni) {
                    Error(pos,
                          "Target specific LLVM intrinsic \"%s\" requires feature \"avx512_vnni\" or \"avx_vnni\" "
                          "not supported on \"%s\" CPU.",
                          fullName.c_str(), this->getCPU().c_str());
                    return false;
                }

                // AVX2-VNNI (avx_vnni only) supports 128/256-bit widths but not 512-bit
                if (hasAvxVnni && !hasAvx512Vnni) {
                    size_t lastDot = name.rfind('.');
                    if (lastDot != llvm::StringRef::npos && name.substr(lastDot + 1) == "512") {
                        Error(pos,
                              "Target specific LLVM intrinsic \"%s\" requires 512-bit AVX-512 support not "
                              "available on \"%s\" CPU (only AVX2-VNNI available).",
                              fullName.c_str(), this->getCPU().c_str());
                        return false;
                    }
                }
            } else if (!hasFeature(requiredFeature)) {
                Error(pos,
                      "Target specific LLVM intrinsic \"%s\" requires feature \"%s\" not supported on \"%s\" "
                      "CPU.",
                      fullName.c_str(), requiredFeature.c_str(), this->getCPU().c_str());
                return false;
            }
        }
        // Otherwise, validate that the CPU supports the base feature (prefix)
        else if (!hasFeature(intrinsicPrefix)) {
            Error(pos, "Target specific LLVM intrinsic \"%s\" not supported on \"%s\" CPU.", fullName.c_str(),
                  this->getCPU().c_str());
            return false;
        }
    } else if (name.consume_front("arm.") == true) {
        if (m_arch != Arch::arm) {
            Error(pos, "LLVM intrinsic \"%s\" supported only on \"arm\" target architecture.", fullName.c_str());
            return false;
        }
        // TODO: Check the features of the target.
    } else if (name.consume_front("aarch64.") == true) {
        if (m_arch != Arch::aarch64) {
            Error(pos, "LLVM intrinsic \"%s\" supported only on \"aarch64\" target architecture.", fullName.c_str());
            return false;
        }
        // TODO: Check the features of the target.
    } else if (isTargetIntrinsic) {
        // Intrinsics of other targets can't be selected by the backend.
        const char *prefix = nullptr;
        switch (m_arch) {
        case Arch::riscv64:
            prefix = "riscv.";
            break;
        case Arch::ppc64le:
            prefix = "ppc.";
            break;
        case Arch::wasm32:
        case Arch::wasm64:
            prefix = "wasm.";
            break;
        default:
            break;
        }
        if (prefix == nullptr || !name.starts_with(prefix)) {
            Error(pos, "LLVM intrinsic \"%s\" is not supported on \"%s\" target architecture.", fullName.c_str(),
                  ArchToString(m_arch).c_str());
            return false;
        }
    }
    return true;
}

std::string Target::SupportedCPUs() {
    AllCPUs a;
    return a.HumanReadableListOfNames();
}

llvm::Triple Target::GetTriple() const { return m_forJit ? m_tmParams.triple : getRequestedTriple(); }

llvm::Triple Target::getRequestedTriple() const {
    llvm::Triple triple;
    llvm::VersionTuple darwinVersionMin = g->darwinVersionMin;
    switch (g->target_os) {
    case TargetOS::windows:
        if (m_arch == Arch::x86) {
            triple.setArchName("i686");
        } else if (m_arch == Arch::x86_64) {
            triple.setArchName("x86_64");
        } else if (m_arch == Arch::arm) {
            Error(SourcePos(), "arm (32 bit) is not supported on Windows, use aarch64 instead.");
            exit(1);
        } else if (m_arch == Arch::aarch64) {
            triple.setArchName("aarch64");
        } else if (m_arch == Arch::xe64) {
            triple.setArchName("spir64");
        } else {
            Error(SourcePos(), "Unknown arch.");
            exit(1);
        }
#ifdef ISPC_XE_ENABLED
        if (m_arch == Arch::xe64) {
            //"spir64-unknown-unknown"
            triple.setVendor(llvm::Triple::VendorType::UnknownVendor);
            triple.setOS(llvm::Triple::OSType::UnknownOS);
            return triple;
        }
#endif
        //"x86_64-pc-windows-msvc"
        triple.setVendor(llvm::Triple::VendorType::PC);
        triple.setOS(llvm::Triple::OSType::Win32);
        triple.setEnvironment(llvm::Triple::EnvironmentType::MSVC);
        break;
    case TargetOS::custom_linux:
    case TargetOS::linux:
        if (m_arch == Arch::x86) {
            triple.setArchName("i686");
        } else if (m_arch == Arch::x86_64) {
            triple.setArchName("x86_64");
        } else if (m_arch == Arch::arm) {
            triple.setArchName("armv8a");
        } else if (m_arch == Arch::aarch64) {
            triple.setArchName("aarch64");
        } else if (m_arch == Arch::riscv64) {
            triple.setArchName("riscv64");
        } else if (m_arch == Arch::ppc64le) {
            triple.setArchName("ppc64le");
        } else if (m_arch == Arch::xe64) {
            triple.setArchName("spir64");
        } else {
            Error(SourcePos(), "Unknown arch.");
            exit(1);
        }
#ifdef ISPC_XE_ENABLED
        if (m_arch == Arch::xe64) {
            //"spir64-unknown-unknown"
            triple.setVendor(llvm::Triple::VendorType::UnknownVendor);
            triple.setOS(llvm::Triple::OSType::UnknownOS);
            return triple;
        }
#endif
        triple.setVendor(llvm::Triple::VendorType::UnknownVendor);
        triple.setOS(llvm::Triple::OSType::Linux);
        if (m_arch == Arch::x86 || m_arch == Arch::x86_64 || m_arch == Arch::aarch64 || m_arch == Arch::xe64) {
            triple.setEnvironment(llvm::Triple::EnvironmentType::GNU);
        } else if (m_arch == Arch::arm) {
            triple.setEnvironment(llvm::Triple::EnvironmentType::GNUEABIHF);
        } else if (m_arch == Arch::riscv64) {
            triple.setEnvironment(llvm::Triple::EnvironmentType::GNU);
        } else if (m_arch == Arch::ppc64le) {
            triple.setEnvironment(llvm::Triple::EnvironmentType::GNU);
        } else {
            Error(SourcePos(), "Unknown arch.");
            exit(1);
        }
        break;
    case TargetOS::freebsd:
        if (m_arch == Arch::x86) {
            triple.setArchName("i686");
        } else if (m_arch == Arch::x86_64) {
            triple.setArchName("amd64");
        } else if (m_arch == Arch::arm) {
            triple.setArchName("armv8a");
        } else if (m_arch == Arch::aarch64) {
            triple.setArchName("aarch64");
        } else if (m_arch == Arch::ppc64le) {
            triple.setArchName("ppc64le");
        } else {
            Error(SourcePos(), "Unknown arch.");
            exit(1);
        }
        triple.setVendor(llvm::Triple::VendorType::UnknownVendor);
        triple.setOS(llvm::Triple::OSType::FreeBSD);
        break;
    case TargetOS::macos:
        // asserts
        if (m_arch == Arch::x86_64) {
            triple.setArchName("x86_64");
        } else if (m_arch == Arch::aarch64) {
            triple.setArchName("arm64");
        } else {
            Error(SourcePos(), "macOS target supports only x86_64 and aarch64.");
            exit(1);
        }
        triple.setVendor(llvm::Triple::VendorType::Apple);
        // If nothing is specified in command line - set default
        if (darwinVersionMin.empty()) {
            darwinVersionMin = (m_arch == Arch::x86_64) ? llvm::VersionTuple(10, 13) : llvm::VersionTuple(11, 0);
        }
        if (darwinVersionMin != darwinUnspecifiedVersion) {
            triple.setOSName(llvm::Triple::getOSTypeName(llvm::Triple::OSType::MacOSX).str() +
                             darwinVersionMin.getAsString());
        } else {
            // If empty string was specified for --darwin-version-min, do not set any version in the triple
            triple.setOS(llvm::Triple::OSType::MacOSX);
        }
        break;
    case TargetOS::android:
        if (m_arch == Arch::x86) {
            triple.setArchName("i686");
        } else if (m_arch == Arch::x86_64) {
            triple.setArchName("x86_64");
        } else if (m_arch == Arch::arm) {
            triple.setArchName("armv8a");
        } else if (m_arch == Arch::aarch64) {
            triple.setArchName("aarch64");
        } else {
            Error(SourcePos(), "Unknown arch.");
            exit(1);
        }
        triple.setVendor(llvm::Triple::VendorType::UnknownVendor);
        triple.setOS(llvm::Triple::OSType::Linux);
        triple.setEnvironment(llvm::Triple::EnvironmentType::Android);
        break;
    case TargetOS::ios:
        if (m_arch != Arch::aarch64) {
            Error(SourcePos(), "iOS target supports only aarch64.");
            exit(1);
        }
        // Note, for iOS arch need to be set to "arm64", instead of "aarch64".
        // Internet say this is for historical reasons.
        // "arm64-apple-ios"
        triple.setArchName("arm64");
        triple.setVendor(llvm::Triple::VendorType::Apple);
        // If nothing is specified in command line - set default
        if (darwinVersionMin.empty()) {
            darwinVersionMin = llvm::VersionTuple(11, 0);
        }

        if (darwinVersionMin != darwinUnspecifiedVersion) {
            triple.setOSName(llvm::Triple::getOSTypeName(llvm::Triple::OSType::IOS).str() +
                             darwinVersionMin.getAsString());
        } else {
            // If empty string was specified for --darwin-version-min, do not set any version in the triple
            triple.setOS(llvm::Triple::OSType::IOS);
        }
        break;
    case TargetOS::ps4:
        if (m_arch != Arch::x86_64) {
            Error(SourcePos(), "PS4 target supports only x86_64.");
            exit(1);
        }
        // "x86_64-scei-ps4"
        triple.setArch(llvm::Triple::ArchType::x86_64);
        triple.setVendor(llvm::Triple::VendorType::SCEI);
        triple.setOS(llvm::Triple::OSType::PS4);
        break;
    case TargetOS::ps5:
        if (m_arch != Arch::x86_64) {
            Error(SourcePos(), "PS5 target supports only x86_64.");
            exit(1);
        }
        // "x86_64-scei-ps4", as "ps5" was not yet officially upstreamed to LLVM.
        triple.setArch(llvm::Triple::ArchType::x86_64);
        triple.setVendor(llvm::Triple::VendorType::SCEI);
        triple.setOS(llvm::Triple::OSType::PS4);
        break;
    case TargetOS::web:
        if (m_arch != Arch::wasm32 && m_arch != Arch::wasm64) {
            Error(SourcePos(), "Web target supports only wasm32 and wasm64.");
            exit(1);
        }
        if (m_arch == Arch::wasm32) {
            triple.setArch(llvm::Triple::ArchType::wasm32);
        } else if (m_arch == Arch::wasm64) {
            triple.setArch(llvm::Triple::ArchType::wasm64);
        }
        triple.setVendor(llvm::Triple::VendorType::UnknownVendor);
        triple.setOS(llvm::Triple::OSType::UnknownOS);
        break;
    case TargetOS::error:
        Error(SourcePos(), "Invalid target OS.");
        exit(1);
    }

    return triple;
}

bool Target::useGather() const { return m_hasGather && !g->opt.disableGathers; }
bool Target::useScatter() const { return m_hasScatter && !g->opt.disableScatters; }

// This function returns string representation of ISA for the purpose of
// mangling. And may return any unique string, preferably short, like
// sse4, avx and etc.
const char *Target::ISAToString(ISA isa) {
    switch (isa) {
#ifdef ISPC_ARM_ENABLED
    case Target::NEON:
        return "neon";
#endif
#ifdef ISPC_PPC64_ENABLED
    case Target::VSX:
        return "vsx";
#endif
#ifdef ISPC_RISCV_ENABLED
    case Target::RV64GCV:
        return "rv64gcv";
#endif
#ifdef ISPC_WASM_ENABLED
    case Target::WASM:
        return "wasm";
#endif
    case Target::SSE2:
        return "sse2";
    case Target::SSE41:
    case Target::SSE42:
        return "sse4";
    case Target::AVX:
        return "avx";
    case Target::AVX2:
        return "avx2";
    case Target::AVX2VNNI:
        return "avx2vnni";
    case Target::SKX_AVX512:
        return "avx512skx";
    case Target::ICL_AVX512:
        return "avx512icl";
    case Target::SPR_AVX512:
        return "avx512spr";
    case Target::GNR_AVX512:
        return "avx512gnr";
    case Target::DMR_AVX10_2:
        return "avx10_2dmr";
    case Target::NVL_AVX10_2:
        return "avx10_2nvl";
#ifdef ISPC_XE_ENABLED
    case Target::XELP:
        return "xelp";
    case Target::XEHPG:
        return "xehpg";
    case Target::XEHPC:
        return "xehpc";
    case Target::XELPG:
        return "xelpg";
    case Target::XE2HPG:
        return "xe2hpg";
    case Target::XE2LPG:
        return "xe2lpg";
#endif
    default:
        FATAL("Unhandled target in ISAToString()");
    }
    return "";
}

const char *Target::GetISAString() const { return ISAToString(m_isa); }

// This function returns string representation of default target corresponding
// to ISA. I.e. for SSE41 it's sse4.1-i32x4, for AVX2 it's avx2-i32x8. This
// string may be used to initialize Target.
const char *Target::ISAToTargetString(ISA isa) {
    switch (isa) {
#ifdef ISPC_ARM_ENABLED
    case Target::NEON:
        return "neon-i32x4";
#endif
#ifdef ISPC_PPC64_ENABLED
    case Target::VSX:
        return "vsx-i32x4";
#endif
#ifdef ISPC_WASM_ENABLED
    case Target::WASM:
        return "wasm-i32x4";
#endif
#ifdef ISPC_XE_ENABLED
    case Target::XELP:
        return "xelp-x16";
    case Target::XEHPG:
        return "xehpg-x16";
    case Target::XEHPC:
        return "xehpc-x16";
    case Target::XELPG:
        return "xelpg-x16";
    case Target::XE2HPG:
        return "xe2hpg-x16";
#endif
    case Target::SSE2:
        return "sse2-i32x4";
    case Target::SSE41:
        return "sse4.1-i32x4";
    case Target::SSE42:
        return "sse4.2-i32x4";
    case Target::AVX:
        return "avx1-i32x8";
    case Target::AVX2:
        return "avx2-i32x8";
    case Target::AVX2VNNI:
        return "avx2vnni-i32x8";
    case Target::SKX_AVX512:
        return "avx512skx-x16";
    case Target::ICL_AVX512:
        return "avx512icl-x16";
    case Target::SPR_AVX512:
        return "avx512spr-x16";
    case Target::GNR_AVX512:
        return "avx512gnr-x16";
    case Target::DMR_AVX10_2:
        return "avx10.2dmr-x16";
    case Target::NVL_AVX10_2:
        return "avx10.2nvl-x8";
    default:
        FATAL("Unhandled target in ISAToTargetString()");
    }
    return "";
}

const char *Target::GetISATargetString() const { return ISAToTargetString(m_isa); }

Target::ISA Target::TargetToISA(ISPCTarget target) {
    switch (target) {
    case ISPCTarget::sse2_i32x4:
    case ISPCTarget::sse2_i32x8:
        return Target::ISA::SSE2;
    case ISPCTarget::sse4_i8x16:
    case ISPCTarget::sse4_i16x8:
    case ISPCTarget::sse4_i32x4:
    case ISPCTarget::sse4_i32x8:
        return Target::ISA::SSE42;
    case ISPCTarget::sse41_i8x16:
    case ISPCTarget::sse41_i16x8:
    case ISPCTarget::sse41_i32x4:
    case ISPCTarget::sse41_i32x8:
        return Target::ISA::SSE41;
    case ISPCTarget::avx1_i32x4:
    case ISPCTarget::avx1_i32x8:
    case ISPCTarget::avx1_i32x16:
    case ISPCTarget::avx1_i64x4:
        return Target::ISA::AVX;
    case ISPCTarget::avx2_i8x32:
    case ISPCTarget::avx2_i16x16:
    case ISPCTarget::avx2_i32x4:
    case ISPCTarget::avx2_i32x8:
    case ISPCTarget::avx2_i32x16:
    case ISPCTarget::avx2_i64x4:
        return Target::ISA::AVX2;
    case ISPCTarget::avx2vnni_i32x4:
    case ISPCTarget::avx2vnni_i32x8:
    case ISPCTarget::avx2vnni_i32x16:
        return Target::ISA::AVX2VNNI;
    case ISPCTarget::avx512skx_x4:
    case ISPCTarget::avx512skx_x8:
    case ISPCTarget::avx512skx_x8_nozmm:
    case ISPCTarget::avx512skx_x16:
    case ISPCTarget::avx512skx_x16_nozmm:
    case ISPCTarget::avx512skx_x32:
    case ISPCTarget::avx512skx_x64:
        return Target::ISA::SKX_AVX512;
    case ISPCTarget::avx512icl_x4:
    case ISPCTarget::avx512icl_x8:
    case ISPCTarget::avx512icl_x16:
    case ISPCTarget::avx512icl_x16_nozmm:
    case ISPCTarget::avx512icl_x32:
    case ISPCTarget::avx512icl_x64:
        return Target::ISA::ICL_AVX512;
    case ISPCTarget::avx512spr_x4:
    case ISPCTarget::avx512spr_x8:
    case ISPCTarget::avx512spr_x16:
    case ISPCTarget::avx512spr_x32:
    case ISPCTarget::avx512spr_x64:
        return Target::ISA::SPR_AVX512;
    case ISPCTarget::avx512gnr_x4:
    case ISPCTarget::avx512gnr_x8:
    case ISPCTarget::avx512gnr_x16:
    case ISPCTarget::avx512gnr_x32:
    case ISPCTarget::avx512gnr_x64:
        return Target::ISA::GNR_AVX512;
    case ISPCTarget::avx10_2dmr_x4:
    case ISPCTarget::avx10_2dmr_x8:
    case ISPCTarget::avx10_2dmr_x16:
    case ISPCTarget::avx10_2dmr_x32:
    case ISPCTarget::avx10_2dmr_x64:
        return Target::ISA::DMR_AVX10_2;
    case ISPCTarget::avx10_2nvl_x4:
    case ISPCTarget::avx10_2nvl_x8:
    case ISPCTarget::avx10_2nvl_x16:
    case ISPCTarget::avx10_2nvl_x32:
    case ISPCTarget::avx10_2nvl_x64:
        return Target::ISA::NVL_AVX10_2;
#ifdef ISPC_ARM_ENABLED
    case ISPCTarget::neon_i8x16:
    case ISPCTarget::neon_i8x32:
    case ISPCTarget::neon_i16x8:
    case ISPCTarget::neon_i16x16:
    case ISPCTarget::neon_i32x4:
    case ISPCTarget::neon_i32x8:
        return Target::ISA::NEON;
#else  // ISPC_ARM_ENABLED
    case ISPCTarget::neon_i8x16:
    case ISPCTarget::neon_i8x32:
    case ISPCTarget::neon_i16x8:
    case ISPCTarget::neon_i16x16:
    case ISPCTarget::neon_i32x4:
    case ISPCTarget::neon_i32x8:
        return Target::ISA::NUM_ISAS;
#endif // ISPC_ARM_ENABLED
#ifdef ISPC_PPC64_ENABLED
    case ISPCTarget::vsx_i8x16:
    case ISPCTarget::vsx_i8x32:
    case ISPCTarget::vsx_i16x8:
    case ISPCTarget::vsx_i16x16:
    case ISPCTarget::vsx_i32x4:
    case ISPCTarget::vsx_i32x8:
        return Target::ISA::VSX;
#else  // ISPC_PPC64_ENABLED
    case ISPCTarget::vsx_i8x16:
    case ISPCTarget::vsx_i8x32:
    case ISPCTarget::vsx_i16x8:
    case ISPCTarget::vsx_i16x16:
    case ISPCTarget::vsx_i32x4:
    case ISPCTarget::vsx_i32x8:
        return Target::ISA::NUM_ISAS;
#endif // ISPC_PPC64_ENABLED
#ifdef ISPC_RISCV_ENABLED
    case ISPCTarget::rvv_x4:
        return Target::ISA::RV64GCV;
#else  // ISPC_RISCV_ENABLED
    case ISPCTarget::rvv_x4:
        return Target::ISA::NUM_ISAS;
#endif // ISPC_RISCV_ENABLED
#ifdef ISPC_WASM_ENABLED
    case ISPCTarget::wasm_i32x4:
        return Target::ISA::WASM;
#else  // ISPC_WASM_ENABLED
    case ISPCTarget::wasm_i32x4:
        return Target::ISA::NUM_ISAS;
#endif // ISPC_WASM_ENABLED
#ifdef ISPC_XE_ENABLED
    case ISPCTarget::xelp_x8:
    case ISPCTarget::xelp_x16:
        return Target::ISA::XELP;
    case ISPCTarget::xehpg_x8:
    case ISPCTarget::xehpg_x16:
        return Target::ISA::XEHPG;
    case ISPCTarget::xehpc_x16:
    case ISPCTarget::xehpc_x32:
        return Target::ISA::XEHPC;
    case ISPCTarget::xelpg_x8:
    case ISPCTarget::xelpg_x16:
        return Target::ISA::XELPG;
    case ISPCTarget::xe2hpg_x16:
    case ISPCTarget::xe2hpg_x32:
        return Target::ISA::XE2HPG;
    case ISPCTarget::xe2lpg_x16:
    case ISPCTarget::xe2lpg_x32:
        return Target::ISA::XE2LPG;
#else  // ISPC_XE_ENABLED
    case ISPCTarget::xelp_x8:
    case ISPCTarget::xelp_x16:
    case ISPCTarget::xehpg_x8:
    case ISPCTarget::xehpg_x16:
    case ISPCTarget::xehpc_x16:
    case ISPCTarget::xehpc_x32:
    case ISPCTarget::xelpg_x8:
    case ISPCTarget::xelpg_x16:
    case ISPCTarget::xe2hpg_x16:
    case ISPCTarget::xe2hpg_x32:
    case ISPCTarget::xe2lpg_x16:
    case ISPCTarget::xe2lpg_x32:
        return Target::ISA::NUM_ISAS;
#endif // ISPC_XE_ENABLED
    case ISPCTarget::host:
    case ISPCTarget::none:
    case ISPCTarget::error:
    case ISPCTarget::generic_i32x4:
    case ISPCTarget::generic_i32x8:
    case ISPCTarget::generic_i8x16:
    case ISPCTarget::generic_i16x8:
    case ISPCTarget::generic_i32x16:
    case ISPCTarget::generic_i64x4:
    case ISPCTarget::generic_i8x32:
    case ISPCTarget::generic_i16x16:
    case ISPCTarget::generic_i1x4:
    case ISPCTarget::generic_i1x8:
    case ISPCTarget::generic_i1x16:
    case ISPCTarget::generic_i1x32:
    case ISPCTarget::generic_i1x64:
        FATAL("Ubiqutous target in TargetToISA()");
        return Target::ISA::NUM_ISAS;
    }
    return Target::ISA::NUM_ISAS;
}

std::string Target::GetTargetSuffix() {
    if (g->isMultiTargetCompilation) {
        return std::string("_") + GetISAString();
    } else {
        return "";
    }
}

llvm::Value *Target::SizeOf(llvm::Type *type, llvm::BasicBlock *insertAtEnd) {
    uint64_t byteSize = getDataLayout()->getTypeStoreSize(type);
    if (m_is32Bit || g->opt.force32BitAddressing) {
        return LLVMInt32((int32_t)byteSize);
    } else {
        return LLVMInt64(byteSize);
    }
}

llvm::Value *Target::StructOffset(llvm::Type *type, int element, llvm::BasicBlock *insertAtEnd) {
    llvm::StructType *structType = llvm::dyn_cast<llvm::StructType>(type);
    if (structType == nullptr || structType->isSized() == false) {
        Assert(m->errorCount > 0);
        return nullptr;
    }

    const llvm::StructLayout *sl = getDataLayout()->getStructLayout(structType);
    Assert(sl != nullptr);

    uint64_t offset = sl->getElementOffset(element);
    if (m_is32Bit || g->opt.force32BitAddressing) {
        return LLVMInt32((int32_t)offset);
    } else {
        return LLVMInt64(offset);
    }
}

void Target::markFuncNameWithRegCallPrefix(std::string &funcName) const { funcName = "__regcall3__" + funcName; }

void Target::markFuncWithTargetAttr(llvm::Function *func) {
    if (m_tf_attributes) {
        func->addFnAttrs(*m_tf_attributes);
    }
}

void Target::markFuncWithCallingConv(llvm::Function *func) {
    assert("markFuncWithCallingConv is deprecated, use llvm::Function::setCallingConv(llvm::CallingConv) and "
           "FunctionType::GetCallingConv() instead.");
    assert(g->calling_conv != CallingConv::uninitialized);
    if (g->calling_conv == CallingConv::x86_vectorcall) {
        func->setCallingConv(llvm::CallingConv::X86_VectorCall);
        // Add x86 vectorcall changes as a separate commit.
        /*
        // We have to jump through some hoops for x86.
        // In LLVM IR for x86, arguments which are to be passed in registers
        // have to marked with 'InReg' attribue.
        // Rules(Ref : https://docs.microsoft.com/en-us/cpp/cpp/vectorcall?view=vs-2019 )
        // Definitions:
        // Integer Type : it fits in the native register size of the processor for example,
        // 4 bytes on an x86 machine.Integer types include pointer, reference, and struct or union types of 4 bytes
        or less.
        // Vector Type : either a floating - point type for example, a float or double or an SIMD vector type for
        // example, __m128 or __m256.
        // Rules for x86: Integer Type : The first two integer type arguments found in the
        // parameter list from left to right are placed in ECX and EDX, respectively.
        // Vector Type : The first six vector type arguments in order from left to right are passed by value in SSE
        vector registers 0 to 5.
        //The seventh and subsequent vector type arguments are passed on the stack by reference to memory allocated
        by the caller.
        // Observations from Clang(Is there somewhere these rules are mentioned??)
        // Integer Type : After first Integer Type greater than 32 bit, other integer types NOT passed in reg.
        // Vector Type : After 6 Vector Type args, if 2 Integer Type registers are not yet used, VectorType args
        // passed by reference via register - TO DO

        if (m_arch == Arch::x86) {
            llvm::Function::arg_iterator argIter = func->arg_begin();
            llvm::FunctionType *fType = func->getFunctionType();
            int numArgsVecInReg = 0;
            int numArgsIntInReg = 0;
            for (; argIter != func->arg_end(); ++argIter) {
                llvm::Type *argType = fType->getParamType(argIter->getArgNo());
                if (argType->isIntegerTy() || argType->isStructTy() || argType->isPointerTy()) {
                    if (((argType->isIntegerTy()) || (argType->isStructTy())) &&
                        (g->target->getDataLayout()->getTypeSizeInBits(argType) > 32)) {
                        numArgsIntInReg = 2;
                        continue;
                    }

                    numArgsIntInReg++;
                    argIter->addAttr(llvm::Attribute::InReg);
                    continue;
                }
                if (((llvm::dyn_cast<llvm::VectorType>(argType) != nullptr) || argType->isFloatTy() ||
                     argType->isDoubleTy())) {
                    numArgsVecInReg++;
                    argIter->addAttr(llvm::Attribute::InReg);
                }

                if ((numArgsIntInReg == 2) && (numArgsVecInReg == 6))
                    break;
            }
        }*/
    }
}

#ifdef ISPC_XE_ENABLED
Target::XePlatform Target::getXePlatform() const {
    AllCPUs a;
    switch (a.GetTypeFromName(m_cpu)) {
    case GPU_TGLLP:
        return XePlatform::xe_lp;
    case GPU_ACM_G10:
    case GPU_ACM_G11:
    case GPU_ACM_G12:
        return XePlatform::xe_hpg;
    case GPU_PVC:
        return XePlatform::xe_hpc;
    case GPU_MTL_U:
    case GPU_MTL_H:
        return XePlatform::xe_lpg;
    case GPU_BMG_G21:
        return XePlatform::xe2_hpg;
    case GPU_LNL_M:
        return XePlatform::xe2_lpg;
    default:
        return XePlatform::xe_hpg;
    }
    return XePlatform::xe_hpg;
}

uint32_t Target::getXeGrfSize() const {
    switch (getXePlatform()) {
    case XePlatform::xe_lp:
    case XePlatform::xe_hpg:
        return 32;
    case XePlatform::xe_lpg:
        return 32;
    case XePlatform::xe_hpc:
    case XePlatform::xe2_hpg:
    case XePlatform::xe2_lpg:
        return 64;
    default:
        return 32;
    }
    return 32;
}

bool Target::hasXePrefetch() const {
    switch (getXePlatform()) {
    case XePlatform::xe_lp:
        return false;
    default:
        return true;
    }
    return false;
}
#endif

///////////////////////////////////////////////////////////////////////////
// Opt

const std::vector<std::pair<const char *, Opt::APXFeature>> &Opt::APXFeatureTable() {
    // All APX sub-features are recognized by the LLVM X86 backend on the LLVM
    // versions ISPC supports except jmpabs, which is only recognized from
    // LLVM 23.0 on (so its bit is never set in disableAPX before then).
    static const std::vector<std::pair<const char *, Opt::APXFeature>> table = {
        {"egpr", APX_egpr},     {"ndd", APX_ndd},   {"push2pop2", APX_push2pop2},
        {"ppx", APX_ppx},       {"ccmp", APX_ccmp}, {"cf", APX_cf},
        {"nf", APX_nf},         {"zu", APX_zu},
#if ISPC_LLVM_VERSION >= ISPC_LLVM_23_0
        {"jmpabs", APX_jmpabs},
#endif
    };
    return table;
}

unsigned int Target::getEnabledAPXFeatures() const {
    // APX exists only in 64-bit mode.
    if (m_arch != Arch::x86_64 || !ISPCTargetIsApxCapable(m_ispc_target)) {
        return 0;
    }
    // Query the effective backend features: some APX sub-features (e.g. cf)
    // are disabled by default.
    Assert(m_targetMachine != nullptr);
#if ISPC_LLVM_VERSION >= ISPC_LLVM_23_0
    const llvm::MCSubtargetInfo &subtarget = m_targetMachine->getMCSubtargetInfo();
#else
    const llvm::MCSubtargetInfo &subtarget = *m_targetMachine->getMCSubtargetInfo();
#endif
    unsigned int enabled = 0;
    for (auto const &f : Opt::APXFeatureTable()) {
        if (subtarget.checkFeatures(std::string("+") + f.first)) {
            enabled |= f.second;
        }
    }
    return enabled;
}

std::string Opt::APXDisableFeatureString(unsigned int mask) {
    std::string features;
    for (auto const &f : APXFeatureTable()) {
        if (mask & f.second) {
            features += features.empty() ? "-" : ",-";
            features += f.first;
        }
    }
    return features;
}

bool ispc::TargetUsesZMM(ISPCTarget target) {
    switch (g->opt.zmmUsage) {
    case Opt::ZMMUsage::Enable:
        return true;
    case Opt::ZMMUsage::Disable:
        return false;
    case Opt::ZMMUsage::Default:
        break;
    }
    return !ISPCTargetIsAVX512x8(target);
}

Opt::Opt() {
    level = 2;
    fastMath = FastMathMode::None;
    fastMaskedVload = false;
    force32BitAddressing = true;
    unrollLoops = true;
    disableAsserts = false;
    disableGathers = false;
    disableScatters = false;
    disableFMA = false;
    forceAlignedMemory = false;
    enableLoadStoreVectorizer = false;
    enableSLPVectorizer = false;
    disableMaskAllOnOptimizations = false;
    disableHandlePseudoMemoryOps = false;
    disableBlendedMaskedStores = false;
    disableCoherentControlFlow = false;
    disableUniformControlFlow = false;
    disableGatherScatterOptimizations = false;
    disableMaskedStoreToStore = false;
    disableGatherScatterFlattening = false;
    disableUniformMemoryOptimizations = false;
    disableCoalescing = false;
    zmmUsage = ZMMUsage::Default;
    disableAPX = 0;
    resetFTZ_DAZ = false;
#ifdef ISPC_XE_ENABLED
    disableXeGatherCoalescing = false;
    thresholdForXeGatherCoalescing = 0;
    enableForeachInsideVarying = false;
    emitXeHardwareMask = false;
    enableXeUnsafeMaskedLoad = false;
#endif
}

///////////////////////////////////////////////////////////////////////////
// Globals

Globals::Globals() {
    target_registry = TargetLibRegistry::getTargetLibRegistry();

    mathLib = Globals::MathLib::Math_ISPC;
    codegenOptLevel = Globals::CodegenOptLevel::Aggressive;

    includeStdlib = true;
    runCPP = true;
    onlyCPP = false;
    functionSections = false;
    ignoreCPPErrors = false;
    debugPrint = false;
    debugPM = false;
    debugPMTimeTrace = false;
    dumpMemoryPlans = false;
    astDump = Globals::ASTDumpKind::None;
    dumpFile = false;
    genStdlib = false;
    isSlimBinary = false;
    printTarget = false;
    mockHostTarget = ISPCTarget::none;
    mockHostOSAPX = -1;
    NoOmitFramePointer = false;
    debugIR = -1;
    disableWarnings = false;
    warningsAsErrors = false;
    wrapSignedInt = false;
    quiet = false;
    forceColoredOutput = false;
    disableLineWrap = false;
    emitPerfWarnings = true;
    emitInstrumentation = false;
    noPragmaOnce = false;
    generateDebuggingSymbols = false;
    debugInfoType = Globals::DebugInfoType::None;
    generateDWARFVersion = 5;
    sampleProfilingDebugInfo = false;
    profileSampleUse = "";
    mangleFunctionsWithTarget = false;
    generateInternalExportFunctions = true;
    isMultiTargetCompilation = false;
    darwinVersionMin = llvm::VersionTuple();
    errorLimit = -1;
    includeFloat16Conversions = false;

    enableTimeTrace = false;
    disableTargetValidation = false;
    // set default granularity to 500.
    timeTraceGranularity = 500;
    target = nullptr;
    ctx = new llvm::LLVMContext;
    SSPLevel = SSPKind::SSPNone;

#ifdef ISPC_XE_ENABLED
    stackMemSize = 0;
#endif

#ifdef ISPC_HOST_IS_WINDOWS
    _getcwd(currentDirectory, sizeof(currentDirectory));
#else
    if (getcwd(currentDirectory, sizeof(currentDirectory)) == nullptr) {
        FATAL("Current directory path is too long!");
    }
#endif
    forceAlignment = -1;
    dllExport = false;

    // Target OS defaults to host OS.
    target_os = GetHostOS();

    // Set calling convention to 'uninitialized'.
    // This needs to be set once target OS is decided.
    calling_conv = CallingConv::uninitialized;
}

Globals::~Globals() {
    if (ctx) {
        delete ctx;
        ctx = nullptr;
    }
}

///////////////////////////////////////////////////////////////////////////
// StorageClass

StorageClass::StorageClass(Kind kind) : m_kind(kind) {}
StorageClass::operator StorageClass::Kind() const { return m_kind; }

std::string StorageClass::GetString() const {
    switch (m_kind) {
    case Kind::NONE:
        return "";
    case Kind::EXT:
        return "extern";
    case Kind::STATIC:
        return "static";
    case Kind::TYPEDEF:
        return "typedef";
    case Kind::EXT_C:
        return "extern \"C\"";
    case Kind::EXT_SYCL:
        return "extern \"SYCL\"";
    default:
        FATAL("Unhandled storage class in lGetStorageClassName");
        return "";
    }
}

bool StorageClass::IsNone() const { return m_kind == Kind::NONE; }
bool StorageClass::IsExtern() const { return m_kind == Kind::EXT; }
bool StorageClass::IsStatic() const { return m_kind == Kind::STATIC; }
bool StorageClass::IsTypedef() const { return m_kind == Kind::TYPEDEF; }
bool StorageClass::IsExternC() const { return m_kind == Kind::EXT_C; }
bool StorageClass::IsExternSYCL() const { return m_kind == Kind::EXT_SYCL; }
bool StorageClass::IsAnyExtern() const { return IsExtern() || IsExternC() || IsExternSYCL(); }

///////////////////////////////////////////////////////////////////////////
// SourcePos

SourcePos::SourcePos(const char *n, int fl, int fc, int ll, int lc) {
    name = n;
    if (name == nullptr) {
        if (m != nullptr && m->module != nullptr) {
            name = m->module->getModuleIdentifier().c_str();
        } else {
            name = "(unknown)";
        }
    }
    first_line = fl;
    first_column = fc;
    last_line = ll != 0 ? ll : fl;
    last_column = lc != 0 ? lc : fc;
    order = 0;
}

llvm::DIFile *
// llvm::MDFile*
SourcePos::GetDIFile() const {
    auto [directory, filename] = GetDirectoryAndFileName(g->currentDirectory, name);
    llvm::DIFile *ret = m->diBuilder->createFile(filename, directory);
    return ret;
}

llvm::DINamespace *SourcePos::GetDINamespace() const {
    llvm::DIScope *discope = GetDIFile();
    llvm::DINamespace *ret = m->diBuilder->createNameSpace(discope, "ispc", true);
    return ret;
}

void SourcePos::Print() const {
    printf(" <%s:%d.%d - %d.%d> ", name, first_line, first_column, last_line, last_column);
}

bool SourcePos::operator==(const SourcePos &p2) const {
    return (!strcmp(name, p2.name) && first_line == p2.first_line && first_column == p2.first_column &&
            last_line == p2.last_line && last_column == p2.last_column);
}

SourcePos ispc::Union(const SourcePos &p1, const SourcePos &p2) {
    // The order of the range is the order of its first known token.
    unsigned int order = (p1.order == 0 || p2.order == 0) ? std::max(p1.order, p2.order) : std::min(p1.order, p2.order);
    if (strcmp(p1.name, p2.name) != 0) {
        SourcePos ret = p1;
        ret.order = order;
        return ret;
    }

    SourcePos ret;
    ret.name = p1.name;
    ret.first_line = std::min(p1.first_line, p2.first_line);
    ret.first_column = std::min(p1.first_column, p2.first_column);
    ret.last_line = std::max(p1.last_line, p2.last_line);
    ret.last_column = std::max(p1.last_column, p2.last_column);
    ret.order = order;
    return ret;
}

BookKeeper &BookKeeper::in() {
    static BookKeeper instance;
    return instance;
}

// Traverse all bookkeeped objects and call delete for every one.
void BookKeeper::freeAll() { BookKeeper::in().freeOne<Traceable>(); }
