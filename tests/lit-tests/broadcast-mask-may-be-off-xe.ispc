// A gather whose lanes all read one address becomes a scalar load and a
// broadcast. With a mask that may be all off the CPU targets mask the scalar
// load (broadcast-mask-may-be-off.ispc); the SPIR-V translator doesn't handle
// that one-lane masked load, so on Xe the gather stays, and the module
// translates to SPIR-V.

// RUN: %{ispc} %s --target=xehpg-x16 --arch=xe64 --nostdlib --nowrap --woff -O2 --emit-llvm-text -o - | FileCheck %s
// RUN: %{ispc} %s --target=xehpg-x16 --arch=xe64 --nostdlib --nowrap --woff -O2 --emit-spirv -o %t.spv

// REQUIRES: XE_ENABLED

// CHECK-LABEL: define {{.*}} @f___
// CHECK-NOT: @llvm.masked.load
// CHECK: @llvm.genx.svm.gather
// CHECK-NOT: @llvm.masked.load
// CHECK: ret
int f(uniform int p[], uniform int i) { return p[(varying int)i]; }
