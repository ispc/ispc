// The gathers that the target defines no builtin for are expanded in place,
// so the address of one is that of an internal function whose body is the
// expanded gather, and the symbol does not stay undefined. A builtin that the
// target defines, __gather_base_offsets32_i32 on avx2-i32x8, keeps its address.

// RUN: %{ispc} --target=sse4-i32x4 -O2 --nowrap --woff --emit-llvm-text %s -o - | FileCheck %s
// RUN: %{ispc} --target=sse4-i32x4 -O0 --nowrap --woff --emit-llvm-text %s -o - | FileCheck %s
// RUN: %{ispc} --target=generic-i32x4 -O2 --nowrap --woff --emit-llvm-text %s -o - | FileCheck %s
// RUN: %{ispc} --target=avx2-i32x8 -O2 --nowrap --woff --emit-llvm-text %s -o - | FileCheck %s --check-prefixes=CHECK,BUILTIN
// REQUIRES: X86_ENABLED

// CHECK-LABEL: define {{.*}}ptr @address(
// CHECK: ptr @__gather_base_offsets32_i8.address
// BUILTIN-LABEL: define {{.*}}ptr @address32(
// BUILTIN: ret ptr @__gather_base_offsets32_i32{{$}}
// CHECK-LABEL: define internal <{{[0-9]+}} x i8> @__gather_base_offsets32_i8.address(
// CHECK-NOT: call {{.*}}@__gather_base_offsets32_i8(
// CHECK: load i8, ptr
// CHECK-NOT: declare {{.*}}@__gather_base_offsets32_i8(
// BUILTIN-NOT: @__gather_base_offsets32_i32.address
export void *uniform address() { return (void *uniform)__gather_base_offsets32_i8; }

#if TARGET_WIDTH == 8
export void *uniform address32() { return (void *uniform)__gather_base_offsets32_i32; }
#endif
