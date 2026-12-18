// A select of varying pointers under a uniform condition, which InstCombine
// turns into a select of their integers before LowerPointerVectors, gets a
// condition with a lane per value, as SPIR-V needs.

// RUN: %{ispc} %s --target=xehpg-x16 -O2 --nowrap --woff --emit-llvm-text -o - | FileCheck %s
// RUN: %{ispc} %s --target=xehpg-x16 -O2 --nowrap --woff --emit-spirv -o %t.spv

// REQUIRES: XE_ENABLED

// CHECK-LABEL: define {{.*}}@pick___
// CHECK-NOT: select i1 {{.*}}, <16 x
// CHECK: ret <16 x i32>
int pick(uniform int p[], uniform int *varying q, int i, uniform bool b) {
    uniform int *varying s = b ? p + i : q;
    return *s;
}
