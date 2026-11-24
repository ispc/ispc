// With 32-bit addressing on a 64-bit target, the difference of two pointers is
// a 32-bit number of elements, but its byte delta may not fit in 32 bits:
// 2^29 elements of 4 bytes are 2^31 bytes. The delta is divided at 64 bits,
// then the number of elements is narrowed.

// RUN: %{ispc} %s --target=sse4-i32x4 --addressing=32 -O2 --nowrap --emit-llvm-text -o - | FileCheck %s

// REQUIRES: X86_ENABLED

// CHECK-LABEL: define void @varying_diff(
// CHECK: sdiv <4 x i64> %{{.*}}, splat (i64 4)
// CHECK: trunc <4 x i64> %{{.*}} to <4 x i32>
export void varying_diff(uniform int p[], uniform int out[]) {
    uniform int *varying q = p + (0x20000000u + (uint32)programIndex);
    out[programIndex] = q - p;
}

// CHECK-LABEL: define {{.*}}i32 @uniform_diff(
// CHECK: ret i32 536870912
export uniform int uniform_diff(uniform int p[]) {
    uniform int *uniform q = p + 0x20000000u;
    return q - p;
}
