// A varying ?: of varying pointers is a select of the vectors of pointers
// (of their integers once lowered), not a masked store through memory, which
// would hide the pointers behind a reload.

// RUN: %{ispc} %s --target=avx2-i32x8 --nostdlib --nowrap -O0 --emit-llvm-text -o - | FileCheck %s
// RUN: %{ispc} %s --target=sse4-i32x4 --arch=x86 --nostdlib --nowrap -O0 --emit-llvm-text -o - | FileCheck %s

// REQUIRES: X86_ENABLED && !MACOS_HOST

// CHECK-LABEL: @pick___
// CHECK-NOT: __pseudo_masked_store
// CHECK: select <{{[0-9]+}} x i1> %{{.*}}, <{{[0-9]+}} x {{ptr|i32|i64}}> %{{.*}}, <{{[0-9]+}} x {{ptr|i32|i64}}> %{{.*}}
// CHECK-NOT: __pseudo_masked_store
// CHECK: ret <{{[0-9]+}} x ptr>
uniform float *varying pick(bool c, uniform float *varying a, uniform float *varying b) { return c ? a : b; }
