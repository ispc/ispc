// This test verifies that JIT compilation rejects targets whose architecture
// differs from the host's, since the JIT runs the code in this process, and
// still accepts a target of the host architecture.

// RUN: %{cxx} -x c++ -std=c++17 -I%{ispc_include} %s -L%{ispc_lib} -lispc -o %t.bin
// RUN: env LD_LIBRARY_PATH=%{ispc_lib} %t.bin %t.ispc 2>&1 | FileCheck %s

// REQUIRES: LINUX_HOST && X86_64_HOST && X86_ENABLED && ARM_ENABLED
// REQUIRES: ISPC_LIBRARY_JIT && !ASAN_RUN

// CHECK: Error: JIT compilation for "aarch64{{.*}}" is not supported on host "x86_64{{.*}}".
// CHECK: --arch=aarch64: rejected
// CHECK: Error: JIT compilation for "i686{{.*}}" is not supported on host "x86_64{{.*}}".
// CHECK: --arch=x86: rejected
// CHECK: --arch=x86-64: compiled
// CHECK-NOT: FAILED

#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "ispc/ispc.h"

static void lCompile(const std::string &file, const std::vector<std::string> &targetArgs) {
    std::vector<std::string> args = {file, "--nowrap"};
    args.insert(args.end(), targetArgs.begin(), targetArgs.end());
    auto engine = ispc::ISPCEngine::CreateFromArgs(args);
    if (!engine) {
        std::cout << targetArgs[0] << ": FAILED to create the engine\n";
        return;
    }
    if (engine->CompileFromFileToJit(file) != 0) {
        std::cout << targetArgs[0] << ": rejected" << std::endl;
    } else if (engine->GetJitFunction("add") != nullptr) {
        std::cout << targetArgs[0] << ": compiled" << std::endl;
    } else {
        std::cout << targetArgs[0] << ": FAILED to find the function" << std::endl;
    }
}

int main(int argc, char **argv) {
    std::string file = argc > 1 ? argv[1] : "add.ispc";
    std::ofstream(file) << "export uniform int add(uniform int a, uniform int b) { return a + b; }\n";
    if (!ispc::Initialize()) {
        std::cout << "Initialize: FAILED\n";
        return 1;
    }
    lCompile(file, {"--arch=aarch64", "--target=neon-i32x4"});
    lCompile(file, {"--arch=x86", "--target=sse4-i32x4"});
    lCompile(file, {"--arch=x86-64", "--target=sse4-i32x4"});
    ispc::Shutdown();
    return 0;
}
