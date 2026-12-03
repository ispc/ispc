// This test verifies that JIT compilation for --target=host does not use the
// features of the selected CPU model that the host lacks. qemu-x86_64 runs the
// test on an emulated Nehalem host without POPCNT, where the popcnt
// instruction raises SIGILL. The host ISA is SSE4.2, whose CPU model corei7
// implies POPCNT.

// RUN: %{cxx} -x c++ -std=c++17 -I%{ispc_include} %s -L%{ispc_lib} -lispc -o %t.bin
// RUN: env LD_LIBRARY_PATH=%{ispc_lib} qemu-x86_64 -cpu Nehalem,-popcnt %t.bin %t.ispc 2>&1 | FileCheck %s

// REQUIRES: LINUX_HOST && X86_ENABLED && X86_64_HOST && QEMU_X86_64_INSTALLED
// REQUIRES: ISPC_LIBRARY_JIT && !ASAN_RUN

// CHECK: --target=host: ok
// CHECK-NOT: FAILED

#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "ispc/ispc.h"

typedef int (*count_bits_t)(int);

int main(int argc, char **argv) {
    std::string file = argc > 1 ? argv[1] : "count_bits.ispc";
    std::ofstream(file) << "export uniform int count_bits(uniform int i) { return popcnt(i); }\n";
    if (!ispc::Initialize()) {
        std::cout << "Initialize: FAILED\n";
        return 1;
    }
    {
        auto engine = ispc::ISPCEngine::CreateFromArgs({file, "--target=host", "--nowrap"});
        if (!engine || engine->CompileFromFileToJit(file) != 0) {
            std::cout << "--target=host: FAILED to compile\n";
            return 1;
        }
        auto f = reinterpret_cast<count_bits_t>(engine->GetJitFunction("count_bits"));
        if (!f) {
            std::cout << "--target=host: FAILED to find count_bits\n";
            return 1;
        }
        bool ok = f(0) == 0 && f(1) == 1 && f(0x0f0f) == 8 && f(-1) == 32;
        std::cout << "--target=host: " << (ok ? "ok" : "FAILED") << "\n";
    }
    ispc::Shutdown();
    return 0;
}
