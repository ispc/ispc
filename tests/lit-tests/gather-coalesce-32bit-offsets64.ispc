// On a 32-bit target, the coalescer takes the offset of a factored gather
// with 64-bit offsets to the pointer width by truncating it: the address
// wraps at 2^32.

// RUN: %{ispc} %s --arch=x86 --target=sse4-i32x4 --nowrap -O2 --emit-llvm-text -o - | FileCheck %s

// REQUIRES: X86_ENABLED && !MACOS_HOST

// CHECK-LABEL: @f(
// CHECK: trunc i64 %x to i32
// CHECK-NOT: @__pseudo_gather
export void f(uniform int8 p[], uniform int64 x, uniform int r[]) {
    r[programIndex] = __pseudo_gather_factored_base_offsets64_i32(p, x, 1, (int64)(8 * programIndex), (UIntMaskType)-1);
}
