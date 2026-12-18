// The Xe gathers and scatters with 32-bit offsets add the sign extended,
// scaled offsets to the whole 64-bit base, not to its low 32 bits.

// RUN: %{ispc} %s --target=xehpg-x16 -O2 --nowrap --woff --emit-llvm-text -o - | FileCheck %s

// REQUIRES: XE_ENABLED

// CHECK-LABEL: define spir_func <16 x i32> @g32___
// CHECK-NOT: trunc
// CHECK-DAG: sext <16 x i32> %o to <16 x i64>
// CHECK-DAG: ptrtoint ptr %p to i64
// CHECK-NOT: trunc
// CHECK: @llvm.genx.svm.gather
int g32(uniform int8 p[], int o, bool m) { return __pseudo_gather_base_offsets32_i32(p, 4, o, m); }

// CHECK-LABEL: define spir_func void @s32___
// CHECK-NOT: trunc
// CHECK-DAG: sext <16 x i32> %o to <16 x i64>
// CHECK-DAG: ptrtoint ptr %p to i64
// CHECK-NOT: trunc
// CHECK: @llvm.genx.svm.scatter
void s32(uniform int8 p[], int o, int v, bool m) { __pseudo_scatter_base_offsets32_i32(p, 4, o, v, m); }
