// A scatter to consecutive elements can become a masked store at the address
// of the first lane that is on, found from the mask as an integer. SPIR-V has
// no bitcast of a vector of booleans to an integer, so Xe keeps the scatter.

// RUN: %{ispc} %s --target=xehpg-x16 -O2 --nowrap --emit-llvm-text -o - | FileCheck %s

// REQUIRES: XE_ENABLED

// CHECK-LABEL: define spir_func void @move
// CHECK-NOT: bitcast <16 x i1>
// CHECK: @llvm.genx.svm.scatter
// CHECK-NOT: bitcast <16 x i1>
// CHECK: ret void
void move(uniform int p[], uniform int64 s, int v, uniform int n) {
    int64 i = programIndex;
    for (uniform int k = 0; k < n; ++k) {
        p[i] = v;
        i -= s;
    }
}
