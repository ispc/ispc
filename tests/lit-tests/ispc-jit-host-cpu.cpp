// This test verifies that JIT compilation with --cpu of a newer CPU only tunes
// for the host: the code does not use the features of that CPU which the host
// lacks, including the implied ones, e.g. AVX-512 implied by AVX10.2 of Diamond
// Rapids. This holds for --target=host and for generic targets, whose features
// come from the CPU. On a host without them, such code would raise SIGILL.

// RUN: %{cxx} -x c++ -std=c++17 -I%{ispc_include} %s -L%{ispc_lib} -lispc -o %t.bin
// RUN: env LD_LIBRARY_PATH=%{ispc_lib} %t.bin %t.ispc 2>&1 | FileCheck %s

// REQUIRES: LINUX_HOST && X86_ENABLED && X86_64_HOST
// REQUIRES: ISPC_LIBRARY_JIT && !ASAN_RUN
// ISPC rejects --cpu=diamondrapids with the host ISA of Nova Lake.
// UNSUPPORTED: NVL_HOST

// CHECK: --target=host --cpu=diamondrapids: ok
// CHECK: --target=generic-i32x16 --cpu=diamondrapids: ok
// CHECK-NOT: FAILED

#include <fstream>
#include <iostream>
#include <string>

#include "ispc/ispc.h"

typedef void (*inc_t)(int a[], int n);

static void lRun(const std::string &file, const std::string &target) {
    std::string label = "--target=" + target + " --cpu=diamondrapids";
    auto engine = ispc::ISPCEngine::CreateFromArgs({file, "--target=" + target, "--cpu=diamondrapids", "--nowrap"});
    if (!engine || engine->CompileFromFileToJit(file) != 0) {
        std::cout << label << ": FAILED to compile\n";
        return;
    }
    auto f = reinterpret_cast<inc_t>(engine->GetJitFunction("inc"));
    if (!f) {
        std::cout << label << ": FAILED to find inc\n";
        return;
    }
    const int n = 37;
    int a[n];
    for (int i = 0; i < n; ++i) {
        a[i] = i % 20;
    }
    f(a, n);
    bool ok = true;
    for (int i = 0; i < n; ++i) {
        int expected = i % 20 < 10 ? i % 20 + 1 : i % 20;
        ok = ok && a[i] == expected;
    }
    std::cout << label << ": " << (ok ? "ok" : "FAILED") << "\n";
}

int main(int argc, char **argv) {
    std::string file = argc > 1 ? argv[1] : "inc.ispc";
    std::ofstream(file) << "export void inc(uniform int a[], uniform int n) {\n"
                           "    foreach (i = 0 ... n) {\n"
                           "        if (a[i] < 10) {\n"
                           "            a[i] += 1;\n"
                           "        }\n"
                           "    }\n"
                           "}\n";
    if (!ispc::Initialize()) {
        std::cout << "Initialize: FAILED\n";
        return 1;
    }
    lRun(file, "host");
    lRun(file, "generic-i32x16");
    ispc::Shutdown();
    return 0;
}
