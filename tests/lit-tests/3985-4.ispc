// Regression test for https://github.com/ispc/ispc/issues/3985
// On a 32-bit target the index of the GEP is 32 bits wide, the width of the
// pointers, so it isn't extended and the product of the GEP wraps, like the
// pointer, for both signed and unsigned indices.

// RUN: %{ispc} %s --target=avx2-i32x8 --arch=x86 --nostdlib --nowrap -O0 --emit-llvm-text -o - | FileCheck %s

// macOS doesn't support 32-bit x86.
// REQUIRES: X86_ENABLED && !MACOS_HOST

// CHECK-LABEL: define void @gather_unsigned
// CHECK: getelementptr [4 x i8], ptr %p_load, <8 x i32> %i_load
void gather_unsigned(uniform float p[], uniform unsigned int32 idx[], uniform float r[]) {
    unsigned int32 i = idx[programIndex];
    r[programIndex] = p[i];
}

// CHECK-LABEL: define void @gather_signed
// CHECK: getelementptr [4 x i8], ptr %p_load, <8 x i32> %i_load
void gather_signed(uniform float p[], uniform int32 idx[], uniform float r[]) {
    int32 i = idx[programIndex];
    r[programIndex] = p[i];
}
