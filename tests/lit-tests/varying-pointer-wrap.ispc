// Varying addresses wrap at 32 bits where the program says they do.
// With --addressing=32 and --wrap-signed-int, the byte offset of a varying
// GEP is a 32-bit product that wraps, also for an element of 2^31 bytes or
// more: p + 2 is p again. A uint32 converted to a varying pointer is the
// 32-bit sum, extended after it wrapped: base + 131072u * programIndex for
// base = 0xffff0000 is 0x10000 in lane 1, so the uniform base isn't split
// out of the sum.

// RUN: %{ispc} %s --target=sse4-i32x4 --addressing=32 --wrap-signed-int --nowrap -O0 --woff --emit-llvm-text -o - | FileCheck %s --check-prefix=WRAP
// RUN: %{ispc} %s --target=sse4-i32x4 --addressing=32 --wrap-signed-int --nowrap -O2 --woff --emit-llvm-text -o - | FileCheck %s --check-prefix=WRAP2
// RUN: %{ispc} %s --target=sse4-i32x4 --addressing=32 --no-wrap-signed-int --nowrap -O0 --woff --emit-llvm-text -o - | FileCheck %s --check-prefix=NOWRAP
// RUN: %{ispc} %s --target=avx2-i32x8 --nowrap -O0 --woff --emit-llvm-text -o - | FileCheck %s --check-prefix=INT32

// REQUIRES: X86_ENABLED

struct Big {
    int8 a[1073741824];
    int8 b[1073741824];
};

// WRAP-LABEL: @big_step___
// WRAP: mul <4 x i32> %{{.*}}, splat (i32 -2147483648)
// WRAP2-LABEL: @big_step___
// WRAP2: getelementptr i8, ptr %p, <4 x i64> <i64 0, i64 -2147483648, i64 0, i64 -2147483648>
// NOWRAP-LABEL: @big_step___
// NOWRAP: getelementptr [2147483648 x i8], <4 x ptr>
int64 big_step(uniform Big *uniform p) {
    uniform Big *varying q = p + programIndex;
    return (int64)q - (uniform int64)p;
}

// INT32-LABEL: @read32___
// INT32-NOT: inttoptr i32
// INT32: ret <8 x i8>
int8 read32(uniform uint32 base) { return ((uniform int8 *varying)(base + 131072u * (uint32)programIndex))[0]; }
