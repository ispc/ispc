// This test verifies that a JIT engine still compiles and runs code for its own
// target after another engine is created and used. Each engine has its own
// options, target and LLVM context, and its JIT must not keep pointers into
// another engine's state, such as the LLVM 24 library options. The first
// engine uses SSE2 and the second the host ISA: on an AVX2 or newer host, code
// for the second engine has AVX2 gathers, which the first engine's JIT cannot
// compile, and its programCount differs.

// RUN: %{cxx} -x c++ -std=c++17 -I%{ispc_include} %s -L%{ispc_lib} -lispc -o %t.bin
// RUN: env LD_LIBRARY_PATH=%{ispc_lib} %t.bin %t 2>&1 | FileCheck %s

// REQUIRES: LINUX_HOST && X86_ENABLED && X86_64_HOST
// REQUIRES: ISPC_LIBRARY_JIT && !ASAN_RUN

// CHECK: first engine: programCount 4, ok
// CHECK: second engine: ok
// CHECK: first engine after the second: programCount 4, ok
// CHECK-NOT: FAILED

#include <fstream>
#include <iostream>
#include <memory>
#include <string>

#include "ispc/ispc.h"

typedef int (*func_t)(int);
typedef int (*count_t)();

// Writes a function that returns the sum over the lanes of a gather from a
// table of j * k + 1, and one that returns programCount.
static std::string lWrite(const std::string &prefix, const std::string &name, int k) {
    std::string file = prefix + "." + name + ".ispc";
    std::ofstream(file) << "uniform int " << name << "_table[64];\n"
                        << "export uniform int " << name << "(uniform int n) {\n"
                        << "    foreach (j = 0 ... 64) {\n"
                        << "        " << name << "_table[j] = j * " << k << " + 1;\n"
                        << "    }\n"
                        << "    return reduce_add(" << name << "_table[(programIndex * 7 + n) & 63]);\n"
                        << "}\n"
                        << "export uniform int " << name << "_count() { return programCount; }\n";
    return file;
}

static std::unique_ptr<ispc::ISPCEngine> lCreate(const std::string &file, const char *target) {
    return ispc::ISPCEngine::CreateFromArgs({file, target, "--nowrap", "--woff"});
}

static void lCompileAndRun(const char *label, ispc::ISPCEngine *engine, const std::string &file,
                           const std::string &name, int k, bool printCount) {
    if (!engine || engine->CompileFromFileToJit(file) != 0) {
        std::cout << label << ": FAILED to compile\n";
        return;
    }
    auto f = reinterpret_cast<func_t>(engine->GetJitFunction(name));
    auto count = reinterpret_cast<count_t>(engine->GetJitFunction(name + "_count"));
    if (!f || !count) {
        std::cout << label << ": FAILED to find " << name << "\n";
        return;
    }
    int expected = 0;
    for (int lane = 0; lane < count(); ++lane) {
        expected += ((lane * 7 + 5) & 63) * k + 1;
    }
    std::cout << label << ": ";
    if (printCount) {
        std::cout << "programCount " << count() << ", ";
    }
    std::cout << (f(5) == expected ? "ok" : "FAILED") << "\n";
}

int main(int argc, char **argv) {
    std::string prefix = argc > 1 ? argv[1] : "engine-reuse";
    std::string file1 = lWrite(prefix, "f1", 2);
    std::string file2 = lWrite(prefix, "f2", 3);
    std::string file3 = lWrite(prefix, "f3", 4);
    if (!ispc::Initialize()) {
        std::cout << "Initialize: FAILED\n";
        return 1;
    }
    {
        auto first = lCreate(file1, "--target=sse2-i32x4");
        lCompileAndRun("first engine", first.get(), file1, "f1", 2, true);
        auto second = lCreate(file2, "--target=host");
        lCompileAndRun("second engine", second.get(), file2, "f2", 3, false);
        lCompileAndRun("first engine after the second", first.get(), file3, "f3", 4, true);
    }
    ispc::Shutdown();
    return 0;
}
