// A varying pointer made from an integer that is the same in every lane,
// inttoptr(splat(u)), is one pointer, inttoptr(u), in every lane: a load of
// it is a broadcast of one element, whatever u is derived from.

// RUN: %{ispc} %s --target=avx2-i32x8 --arch=x86-64 --nostdlib -O2 --emit-llvm-text -o - | FileCheck %s

// REQUIRES: X86_ENABLED

// CHECK-LABEL: @int_broadcast___
// CHECK-NOT: gather
// CHECK: [[P:%[^ ]+]] = getelementptr {{\[4 x i8\]|float}}, ptr %a, i64 %{{[^ ]+}}
// CHECK: load float, ptr [[P]]
// CHECK: shufflevector <8 x float> %{{[^ ]+}}, <8 x float> poison, <8 x i32> zeroinitializer
// CHECK-NOT: gather
// CHECK: {{^}}}
float int_broadcast(uniform float a[], uniform int k) {
    uintptr_t pi = (uintptr_t)&a[k];
    return *((uniform float *varying)pi);
}
