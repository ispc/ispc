// A stack array of structs is aligned at least as its element type: the
// loads and stores of a varying double member take 64-byte alignment on an
// 8-wide AVX2 target, more than the 32 bytes of its native vectors. With a CPU
// that has AVX-512, a 64-byte access to a 32-byte aligned slot faults.

// RUN: %{ispc} %s --target=avx2-i32x8 --nowrap -O0 --emit-llvm-text -o - | FileCheck %s

// REQUIRES: X86_ENABLED

struct V {
    double d;
};

// CHECK-LABEL: @f___
// CHECK: %arr = alloca [2 x %v8_varying_V], align 64
// An array of uniform values keeps the native vector alignment.
// CHECK: %u = alloca [16 x float], align 32
export void f(uniform double out[], uniform int k) {
    varying V arr[2];
    uniform float u[16];
    for (uniform int i = 0; i < 16; ++i)
        u[i] = i;
    arr[k & 1].d = programIndex * 2.0;
    arr[(k + 1) & 1].d = u[programIndex];
    out[programIndex] = arr[k & 1].d + arr[(k + 1) & 1].d;
}
