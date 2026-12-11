// The emulated base-offset gathers compute the address of a lane as
// base + sext(offset) * scale at 64 bits, as the factored gathers do: the
// product of a 32-bit offset and the scale may not fit in 32 bits. avx2 uses
// the builtins of util.m4 for 16-bit elements, neon those of generic.ispc.

// RUN: %{ispc} %s --target=avx2-i32x8 --nowrap -O2 --emit-llvm-text -o - | FileCheck %s
// RUN: %{ispc} %s --target=sse4-i32x4 --nowrap -O2 --emit-llvm-text -o - | FileCheck %s
// RUN: %{ispc} %s --target=neon-i32x4 --arch=aarch64 --nowrap -O2 --emit-llvm-text -o - | FileCheck %s

// REQUIRES: X86_ENABLED && ARM_ENABLED

// CHECK-LABEL: @f(
// CHECK-NOT: {{mul|shl}} {{(nsw )?}}<{{[0-9]+}} x i32>
// CHECK: sext {{.*}}i32{{.*}} to {{.*}}i64
// CHECK-NOT: {{mul|shl}} {{(nsw )?}}<{{[0-9]+}} x i32>
// CHECK: ret void
export void f(uniform int16 p[], uniform int o[], uniform int16 r[]) {
    r[programIndex] =
        __pseudo_gather_base_offsets32_i16((uniform int8 *uniform)p, 2, o[programIndex], (UIntMaskType)__mask);
}
