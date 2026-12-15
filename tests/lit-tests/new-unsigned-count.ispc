// The count of "uniform new" is unsigned. With 32-bit addressing on a 64-bit
// target, it is zero extended to the 64-bit size that posix_memalign takes,
// so a count of 2^31 or more asks for that many bytes, not about 2^64.

// RUN: %{ispc} %s --target=avx2-i32x8 --target-os=linux -O2 --nostdlib --nowrap --emit-llvm-text -o - | FileCheck %s

// REQUIRES: X86_ENABLED && LINUX_ENABLED

// CHECK-LABEL: @new_u32___
// CHECK: zext i32 %n to i64
// CHECK-NOT: sext i32 %n
// CHECK: @posix_memalign
uniform int8 *uniform new_u32(uniform unsigned int n) { return uniform new uniform int8[n]; }
