// This test verifies that JIT compilation rejects x86 targets that use CPU
// features the host lacks: the features that select the target ISA. The ISAs
// are not ordered by features, e.g. Skylake Server has no AVX-VNNI and Nova
// Lake has no AMX. --mock-host-target supplies the host, which has the
// features of its ISA, so the code is only compiled, not run.

// RUN: %{cxx} -x c++ -std=c++17 -I%{ispc_include} %s -L%{ispc_lib} -lispc -o %t.bin
// RUN: env LD_LIBRARY_PATH=%{ispc_lib} %t.bin %t.ispc 2>&1 | FileCheck %s

// REQUIRES: LINUX_HOST && X86_ENABLED && X86_64_HOST && LLVM_22_0+
// REQUIRES: ISPC_LIBRARY_JIT && !ASAN_RUN

// CHECK: avx2-i32x8 host, sse4-i32x4: compiled
// CHECK: avx2-i32x8 host, avx2-i32x8: compiled
// CHECK: Target "avx512skx-x16" needs CPU features that are not available on the host: avx512bw, avx512cd,
// CHECK: avx2-i32x8 host, avx512skx-x16: rejected
// CHECK: Target "avx2vnni-i32x8" needs CPU features that are not available on the host: avxvnni.
// CHECK: avx512skx-x16 host, avx2vnni-i32x8: rejected
// CHECK: avx512gnr-x16 host, avx512spr-x16: compiled
// CHECK: Target "avx512spr-x16" needs CPU features that are not available on the host: amx-bf16, amx-int8, amx-tile,
// CHECK: avx10.2nvl-x8 host, avx512spr-x16: rejected
// CHECK: avx10.2nvl-x8 host, avx512icl-x16: compiled
// CHECK-NOT: FAILED

#include <fstream>
#include <iostream>
#include <string>

#include "ispc/ispc.h"

static void lCompile(const std::string &file, const std::string &host, const std::string &target, bool expected) {
    auto engine = ispc::ISPCEngine::CreateFromArgs(
        {file, "--target=" + target, "--mock-host-target=" + host, "--mock-host-os-apx=on", "--nowrap"});
    bool compiled = engine && engine->CompileFromFileToJit(file) == 0;
    // std::endl orders stdout with the diagnostics on stderr.
    std::cout << host << " host, " << target << ": " << (compiled ? "compiled" : "rejected")
              << (compiled == expected ? "" : " (FAILED)") << std::endl;
}

int main(int argc, char **argv) {
    std::string file = argc > 1 ? argv[1] : "answer.ispc";
    std::ofstream(file) << "export uniform int answer() { return 42; }\n";
    if (!ispc::Initialize()) {
        std::cout << "Initialize: FAILED\n";
        return 1;
    }
    lCompile(file, "avx2-i32x8", "sse4-i32x4", true);
    lCompile(file, "avx2-i32x8", "avx2-i32x8", true);
    lCompile(file, "avx2-i32x8", "avx512skx-x16", false);
    lCompile(file, "avx512skx-x16", "avx2vnni-i32x8", false);
    lCompile(file, "avx512gnr-x16", "avx512spr-x16", true);
    lCompile(file, "avx10.2nvl-x8", "avx512spr-x16", false);
    lCompile(file, "avx10.2nvl-x8", "avx512icl-x16", true);
    ispc::Shutdown();
    return 0;
}
