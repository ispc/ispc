// This test verifies that a JIT engine can still compile and run code after
// another engine is created, which replaces the global state the first engine
// was created with. The JIT must not keep pointers into that state, such as
// the LLVM 24 library options of the old LLVMContext.

// RUN: %{cxx} -x c++ -std=c++17 -I%{ispc_include} %s -L%{ispc_lib} -lispc -o %t.bin
// RUN: env LD_LIBRARY_PATH=%{ispc_lib} %t.bin %t 2>&1 | FileCheck %s

// REQUIRES: LINUX_HOST && X86_ENABLED && X86_64_HOST
// REQUIRES: ISPC_LIBRARY_JIT && !ASAN_RUN

// CHECK: first engine: ok
// CHECK: second engine: ok
// CHECK: first engine after the second: ok
// CHECK-NOT: FAILED

#include <fstream>
#include <iostream>
#include <memory>
#include <string>

#include "ispc/ispc.h"

typedef int (*func_t)(int);

static std::string lWrite(const std::string &prefix, const std::string &name, int k) {
    std::string file = prefix + "." + name + ".ispc";
    std::ofstream(file) << "export uniform int " << name << "(uniform int i) { return i * " << k << " + 1; }\n";
    return file;
}

static std::unique_ptr<ispc::ISPCEngine> lCreate(const std::string &file) {
    return ispc::ISPCEngine::CreateFromArgs({file, "--target=sse2-i32x4", "--nowrap"});
}

static void lCompileAndRun(const char *label, ispc::ISPCEngine *engine, const std::string &file,
                           const std::string &name, int k) {
    if (!engine || engine->CompileFromFileToJit(file) != 0) {
        std::cout << label << ": FAILED to compile\n";
        return;
    }
    auto f = reinterpret_cast<func_t>(engine->GetJitFunction(name));
    std::cout << label << ": " << (f && f(5) == 5 * k + 1 ? "ok" : "FAILED") << "\n";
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
        auto first = lCreate(file1);
        lCompileAndRun("first engine", first.get(), file1, "f1", 2);
        auto second = lCreate(file2);
        lCompileAndRun("second engine", second.get(), file2, "f2", 3);
        lCompileAndRun("first engine after the second", first.get(), file3, "f3", 4);
    }
    ispc::Shutdown();
    return 0;
}
