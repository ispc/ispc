// A varying pointer built from the integer of a pointer plus constant lane
// offsets has the pointer as its base: the lanes can't reach another object.
// The access is one vector load. With offsets of an integer argument it stays
// a gather (address-gap-provenance.ispc).

// RUN: %{ispc} %s --target=avx2-i32x8 --nowrap -O2 --emit-asm -o - | FileCheck %s

// REQUIRES: X86_ENABLED

// CHECK-LABEL: f___
// CHECK-NOT: gather
// CHECK: vmovups (%{{rdi|rcx}}), %ymm0
// CHECK-NOT: gather
// CHECK: ret
export void f(uniform int a[], uniform int o[]) {
    uniform int *varying p = (uniform int *varying)((uniform uintptr_t)a + 4 * (uintptr_t)programIndex);
    o[programIndex] = *p;
}

// The same with a global: LLVM folds the lanes to constant expressions.
uniform int ga[8];
// CHECK-LABEL: global___
// CHECK-NOT: gather
// CHECK: vmovups
// CHECK-NOT: gather
// CHECK: ret
export void global(uniform int o[]) {
    uniform int *varying p = (uniform int *varying)((uniform uintptr_t)&ga[0] + 4 * (uintptr_t)programIndex);
    o[programIndex] = *p;
}

// A constant subscript of such a pointer: one load 4 bytes further, no gather.
// CHECK-LABEL: subscript___
// CHECK-NOT: gather
// CHECK: {{vmovups|vmaskmovps}} {{.*}}(%{{[a-z0-9]+}})
// CHECK-NOT: gather
// CHECK: ret
export void subscript(uniform int a[], uniform int o[]) {
    uniform int *varying p = (uniform int *varying)((uniform uintptr_t)a + 4 * (uintptr_t)programIndex);
    o[programIndex] = p[1];
}

// The same with an integer loaded from memory as the base.
// CHECK-LABEL: loaded_subscript___
// CHECK-NOT: gather
// CHECK: {{vmovups|vmaskmovps}} {{.*}}(%{{[a-z0-9]+}})
// CHECK-NOT: gather
// CHECK: ret
export void loaded_subscript(uniform uintptr_t b[], uniform int o[]) {
    uniform int *varying p = (uniform int *varying)(b[0] + 4 * (uintptr_t)programIndex);
    o[programIndex] = p[1];
}
