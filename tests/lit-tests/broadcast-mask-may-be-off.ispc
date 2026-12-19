// A gather whose lanes all read one address becomes a scalar load and a
// broadcast. With a mask that may be all off the gather reads nothing, and the
// address may then be invalid (here an integer 0), so the scalar load is
// masked by whether any lane is on. With an all-on mask it is a plain load.

// RUN: %{ispc} %s --target=avx2-i32x8 -O2 --nowrap --woff --emit-llvm-text -o - | FileCheck %s
// RUN: %{ispc} %s --target=avx2-i32x8 -O2 --nowrap --woff --emit-asm -o - | FileCheck %s --check-prefix=ASM

// REQUIRES: X86_ENABLED

// CHECK-LABEL: define void @lookup(
// CHECK-NOT: @llvm.x86.avx2.gather
// CHECK: call <1 x i32> @llvm.masked.load.v1i32.p0({{.*}}<1 x i1> {{%.*}}, <1 x i32> poison)
// CHECK-NOT: @llvm.x86.avx2.gather
// CHECK: ret void
// ASM-LABEL: lookup:
// ASM: vtestps
// ASM: je [[SKIP:\.?LBB[0-9_]+]]
// ASM: movl ({{%rdi|%rcx}}), %eax
// ASM: [[SKIP]]:
// ASM: ret
export void lookup(uniform uintptr_t p, uniform int n, uniform int out[]) {
    bool active = programIndex < n;
    int v = __pseudo_gather_i32((void *varying)p, (uint32)-(int)active);
    out[programIndex] = active ? v : 9;
}

// CHECK-LABEL: define void @lookup_all_on(
// CHECK-NOT: @llvm.masked.load
// CHECK: load i32, ptr
// CHECK: ret void
export void lookup_all_on(uniform uintptr_t p, uniform int out[]) {
    out[programIndex] = __pseudo_gather_i32((void *varying)p, (uint32)-1);
}
