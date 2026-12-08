// The base+offsets gathers of neon-i8x32 replace the builtins of
// builtins/generic.ispc, which loaded with byte alignment: a gather from a
// byte-aligned array keeps byte-aligned loads. The address of a gather
// builtin that NEON does not define is that of an internal function, so the
// symbol does not stay undefined.

// RUN: %{ispc} --arch=aarch64 --target=neon-i8x32 -O2 --nowrap --woff --emit-llvm-text %s -o - | FileCheck %s
// REQUIRES: ARM_ENABLED

// CHECK-LABEL: define void @byte_aligned(
// CHECK-NOT: load i32, ptr {{.*}}, align 4
// CHECK: load i32, ptr {{.*}}, align 1
// CHECK-NOT: load i32, ptr {{.*}}, align 4
// CHECK: ret void
extern __attribute__((aligned(1))) uniform int buf[64];
export void byte_aligned(uniform int ix[], uniform int out[]) { out[programIndex] = buf[ix[programIndex]]; }

// CHECK-LABEL: define {{.*}}ptr @address(
// CHECK: ret ptr @__gather_base_offsets32_i8.address
// CHECK-LABEL: define internal <32 x i8> @__gather_base_offsets32_i8.address(
// CHECK-NOT: call {{.*}}@__gather_base_offsets32_i8(
// CHECK: load i8, ptr {{.*}}, align 1
// CHECK-NOT: declare {{.*}}@__gather_base_offsets32_i8(
export void *uniform address() { return (void *uniform)__gather_base_offsets32_i8; }
