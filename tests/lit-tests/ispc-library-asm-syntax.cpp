// This test verifies that each engine of the ISPC C++ library emits assembly
// in its own --x86-asm-syntax, even when another engine with a different
// syntax was created before it runs.

// RUN: %{cxx} -x c++ -std=c++17 -I%{ispc_include} %s -L%{ispc_lib} -lispc -o %t.bin
// RUN: env LD_LIBRARY_PATH=%{ispc_lib} %t.bin %t 2>&1 | FileCheck %s

// REQUIRES: LINUX_HOST && X86_ENABLED
// REQUIRES: ISPC_LIBRARY && !ASAN_RUN

// CHECK: att, created before an intel engine: att
// CHECK: intel, created after an att engine: intel
// CHECK: intel, created before an att engine: intel
// CHECK: att, created after an intel engine: att
// CHECK: intel engine: intel
// CHECK: default, created after an intel engine: att
// CHECK-NOT: FAILED

#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "ispc/ispc.h"

static std::unique_ptr<ispc::ISPCEngine> lCreate(const std::string &src, const std::string &out,
                                                 const std::string &syntax) {
    std::vector<std::string> args = {src, "--target=sse4-i32x4", "--nowrap", "--emit-asm", "-o", out};
    if (!syntax.empty()) {
        args.push_back("--x86-asm-syntax=" + syntax);
    }
    return ispc::ISPCEngine::CreateFromArgs(args);
}

// Runs the engine and reports the syntax of the assembly it wrote.
static void lReport(const std::string &name, ispc::ISPCEngine *engine, const std::string &out,
                    const std::string &expected) {
    std::string syntax = "FAILED";
    if (engine && engine->Execute() == 0) {
        std::stringstream asmText;
        asmText << std::ifstream(out).rdbuf();
        syntax = asmText.str().find(".intel_syntax") != std::string::npos ? "intel" : "att";
    }
    std::cout << name << ": " << syntax << (syntax != "FAILED" && syntax != expected ? " (FAILED)" : "") << "\n";
}

int main(int argc, char **argv) {
    std::string base = argc > 1 ? argv[1] : "asm-syntax";
    std::string src = base + ".ispc";
    std::ofstream(src) << "export uniform int add(uniform int a, uniform int b) { return a + b; }\n";
    if (!ispc::Initialize()) {
        std::cout << "Initialize: FAILED\n";
        return 1;
    }
    {
        auto att = lCreate(src, base + ".1.s", "att");
        auto intel = lCreate(src, base + ".2.s", "intel");
        lReport("att, created before an intel engine", att.get(), base + ".1.s", "att");
        lReport("intel, created after an att engine", intel.get(), base + ".2.s", "intel");
    }
    {
        auto intel = lCreate(src, base + ".3.s", "intel");
        auto att = lCreate(src, base + ".4.s", "att");
        lReport("intel, created before an att engine", intel.get(), base + ".3.s", "intel");
        lReport("att, created after an intel engine", att.get(), base + ".4.s", "att");
    }
    {
        auto intel = lCreate(src, base + ".5.s", "intel");
        auto plain = lCreate(src, base + ".6.s", "");
        lReport("intel engine", intel.get(), base + ".5.s", "intel");
        lReport("default, created after an intel engine", plain.get(), base + ".6.s", "att");
    }
    ispc::Shutdown();
    return 0;
}
