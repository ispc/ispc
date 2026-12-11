// This test verifies that JIT compilation checks the features that the target
// ISA needs after disabling the ones the host lacks, as LLVM also disables the
// features that need them. SDE reports the CPUID of Skylake Server without
// F16C (leaf 1, ECX bit 29), which LLVM needs for AVX-512, of Ice Lake Server
// without AVX512VBMI (leaf 7, ECX bit 1), and of Haswell without BMI2 (leaf 7,
// EBX bit 8), which the AVX2 builtins use. An explicit target of an ISA that
// the host lacks is rejected, and the target detected from the host is the
// ISA that the host runs: AVX2, Skylake Server and AVX.

// RUN: %{cxx} -x c++ -std=c++17 -I%{ispc_include} %s -L%{ispc_lib} -lispc -o %t.bin
// RUN: sed -e 's/00100800 7ffaf3ff/00100800 5ffaf3ff/' %{sde_dir}/misc/cpuid/skx/cpuid.def > %t.skx
// RUN: sed -e 's/f3bfbfbf 00405f5e/f3bfbfbf 00405f5c/' %{sde_dir}/misc/cpuid/icl-server/cpuid.def > %t.icx
// RUN: sed -e 's/00000000 00002fbb 00000000/00000000 00002ebb 00000000/' %{sde_dir}/misc/cpuid/hsw/cpuid.def > %t.hsw
// RUN: env LD_LIBRARY_PATH=%{ispc_lib} sde -cpuid_in %t.skx -- %t.bin %t.ispc avx512skx-x16 2>&1 \
// RUN:   | FileCheck %s -check-prefix=SKX
// RUN: env LD_LIBRARY_PATH=%{ispc_lib} sde -cpuid_in %t.icx -- %t.bin %t.ispc avx512skx-x16 2>&1 \
// RUN:   | FileCheck %s -check-prefix=ICX
// RUN: env LD_LIBRARY_PATH=%{ispc_lib} sde -cpuid_in %t.hsw -- %t.bin %t.ispc avx2-i32x8 2>&1 \
// RUN:   | FileCheck %s -check-prefix=HSW

// REQUIRES: LINUX_HOST && X86_ENABLED && X86_64_HOST && SDE_INSTALLED
// REQUIRES: ISPC_LIBRARY_JIT && !ASAN_RUN

// SKX: --target=host: programCount 8
// SKX: Error: Target "avx512skx-x16" needs CPU features that are not available on the host: avx512bw,
// SKX: --target=avx512skx-x16: rejected
// SKX-NOT: FAILED

// ICX: --target=host: programCount 16
// ICX: --target=avx512skx-x16: programCount 16
// ICX-NOT: FAILED

// HSW: --target=host: programCount 8
// HSW: Error: Target "avx2-i32x8" needs CPU features that are not available on the host: bmi2.
// HSW: --target=avx2-i32x8: rejected
// HSW-NOT: FAILED

#include <fstream>
#include <iostream>
#include <string>

#include "ispc/ispc.h"

typedef int (*count_t)();

static void lRun(const std::string &file, const std::string &target) {
    std::string label = "--target=" + target;
    auto engine = ispc::ISPCEngine::CreateFromArgs({file, label, "--nowrap"});
    if (!engine || engine->CompileFromFileToJit(file) != 0) {
        // std::endl orders stdout with the diagnostics on stderr.
        std::cout << label << ": rejected" << std::endl;
        return;
    }
    auto f = reinterpret_cast<count_t>(engine->GetJitFunction("count"));
    std::cout << label << ": " << (f ? "programCount " + std::to_string(f()) : "FAILED to find count") << std::endl;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        std::cout << "Usage: " << argv[0] << " <file> <target>\n";
        return 1;
    }
    std::string file = argv[1];
    // rcp_fast(double) uses AVX-512 instructions on AVX-512 targets.
    std::ofstream(file) << "export uniform int count() { return programCount + (int)(rcp_fast(1.0d) - 1.0d); }\n";
    if (!ispc::Initialize()) {
        std::cout << "Initialize: FAILED\n";
        return 1;
    }
    lRun(file, "host");
    lRun(file, argv[2]);
    ispc::Shutdown();
    return 0;
}
