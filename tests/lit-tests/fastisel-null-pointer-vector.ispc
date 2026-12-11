// A store of a null varying pointer at -O0, where X86 FastISel selects the
// code: a 256-bit vector of null pointers must not reach it as a
// pointer constant, which crashes LLVM 23 with "Cannot emit physreg copy
// instruction".

// RUN: %{ispc} %s --target-os=linux --arch=x86 --target=avx2-i32x8 -O0 --nowrap --emit-asm -o - | FileCheck %s
// RUN: %{ispc} %s --target-os=linux --arch=x86-64 --target=avx2-i32x4 -O0 --nowrap --emit-asm -o - | FileCheck %s

// REQUIRES: X86_ENABLED && LINUX_ENABLED

// CHECK-LABEL: f___
// CHECK: ret
export void f(uniform float RET[]) {
    uniform int *varying ptr = NULL;
    RET[programIndex] = 0;
}
