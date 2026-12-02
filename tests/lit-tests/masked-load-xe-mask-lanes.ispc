// The Xe masked load reads lanes 0 and 15 of the mask to choose between a
// block load and a gather. It extracts them from the mask, as SPIR-V has no
// bitcast of a vector of booleans to an integer.

// RUN: %{ispc} %s --target=xehpg-x16 -O2 --nowrap --emit-llvm-text -o - | FileCheck %s

// REQUIRES: XE_ENABLED

// CHECK-LABEL: define spir_func <16 x i32> @steps
// CHECK-NOT: bitcast <16 x i1>
// CHECK: extractelement <16 x i1> %__mask, i64 0
// CHECK: extractelement <16 x i1> %__mask, i64 15
// CHECK-NOT: bitcast <16 x i1>
// CHECK: ret <16 x i32>
int steps(uniform int p[], uniform int64 b) {
    uniform int *varying a = p + programIndex;
    return a[b];
}
