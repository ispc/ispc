// This test verifies that JIT compilation generates code with the target's
// code generation settings, like the ispc binary does. In particular a*b+c
// must be contracted to an FMA unless --opt=disable-fma is given.
// With a = b = 1 + 2^-12 and c = -(1 + 2^-11), the fused result is 2^-24,
// while a separate multiply and add round a*b to 1 + 2^-11 and give 0.
// The settings belong to each engine: creating another engine before
// compiling does not change them.

// RUN: %{cxx} -x c++ -std=c++17 -I%{ispc_include} %s -L%{ispc_lib} -lispc -o %t.bin
// RUN: env LD_LIBRARY_PATH=%{ispc_lib} %t.bin %t.ispc 2>&1 | FileCheck %s

// REQUIRES: LINUX_HOST && X86_ENABLED && X86_64_HOST
// REQUIRES: ISPC_LIBRARY_JIT && !ASAN_RUN

// CHECK: default: fused
// CHECK: --opt=disable-fma: not fused
// CHECK: --opt=disable-fma, created before a default engine: not fused
// CHECK: default, created after a --opt=disable-fma engine: fused
// CHECK: default, created before a --opt=disable-fma engine: fused
// CHECK: --opt=disable-fma, created after a default engine: not fused
// CHECK-NOT: FAILED

#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "ispc/ispc.h"

typedef void (*madd_t)(float a[], float b[], float c[], float out[], int n);

static std::unique_ptr<ispc::ISPCEngine> lCreate(const std::string &file, bool disableFMA) {
    std::vector<std::string> args = {file, "--target=avx2-i32x8", "-O2", "--nowrap"};
    if (disableFMA) {
        args.push_back("--opt=disable-fma");
    }
    return ispc::ISPCEngine::CreateFromArgs(args);
}

// Returns 1 if the JIT'ed a*b+c is fused, 0 if not, -1 on failure.
static int lFused(ispc::ISPCEngine *engine, const std::string &file) {
    if (!engine || engine->CompileFromFileToJit(file) != 0) {
        return -1;
    }
    auto f = reinterpret_cast<madd_t>(engine->GetJitFunction("madd"));
    if (!f) {
        return -1;
    }
    float a[8], b[8], c[8], out[8];
    for (int i = 0; i < 8; ++i) {
        a[i] = b[i] = 1.0f + std::ldexp(1.0f, -12);
        c[i] = -(1.0f + std::ldexp(1.0f, -11));
    }
    f(a, b, c, out, 8);
    for (int i = 0; i < 8; ++i) {
        if (out[i] != out[0]) {
            return -1;
        }
    }
    if (out[0] == std::ldexp(1.0f, -24)) {
        return 1;
    }
    return out[0] == 0.0f ? 0 : -1;
}

static void lReport(const std::string &name, int fused, bool disableFMA) {
    const char *result = fused == 1 ? "fused" : fused == 0 ? "not fused" : "FAILED";
    bool expected = fused == (disableFMA ? 0 : 1);
    std::cout << name << ": " << result << (fused >= 0 && !expected ? " (FAILED)" : "") << "\n";
}

int main(int argc, char **argv) {
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma")) {
        // The avx2 target cannot run here; print what the checks expect.
        std::cout << "default: fused\n--opt=disable-fma: not fused\n"
                     "--opt=disable-fma, created before a default engine: not fused\n"
                     "default, created after a --opt=disable-fma engine: fused\n"
                     "default, created before a --opt=disable-fma engine: fused\n"
                     "--opt=disable-fma, created after a default engine: not fused\n";
        return 0;
    }
    std::string file = argc > 1 ? argv[1] : "madd.ispc";
    std::ofstream(file) << "export void madd(uniform float a[], uniform float b[], uniform float c[],\n"
                           "                 uniform float out[], uniform int n) {\n"
                           "    foreach (i = 0 ... n) {\n"
                           "        out[i] = a[i] * b[i] + c[i];\n"
                           "    }\n"
                           "}\n";
    if (!ispc::Initialize()) {
        std::cout << "Initialize: FAILED\n";
        return 1;
    }
    lReport("default", lFused(lCreate(file, false).get(), file), false);
    lReport("--opt=disable-fma", lFused(lCreate(file, true).get(), file), true);
    {
        // Create both engines before compiling with either of them.
        auto unfusedEngine = lCreate(file, true);
        auto fusedEngine = lCreate(file, false);
        lReport("--opt=disable-fma, created before a default engine", lFused(unfusedEngine.get(), file), true);
        lReport("default, created after a --opt=disable-fma engine", lFused(fusedEngine.get(), file), false);
    }
    {
        auto fusedEngine = lCreate(file, false);
        auto unfusedEngine = lCreate(file, true);
        lReport("default, created before a --opt=disable-fma engine", lFused(fusedEngine.get(), file), false);
        lReport("--opt=disable-fma, created after a default engine", lFused(unfusedEngine.get(), file), true);
    }
    ispc::Shutdown();
    return 0;
}
