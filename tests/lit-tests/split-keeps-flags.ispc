// The constant split of an offset keeps a value that has no constant part as
// it is, with its flags: 3 * i in a[3 * i + 1] stays a mul nsw, and so does
// i + j in a[3 * (i + j) + 2], so that a later split under the sign extension
// can still take a constant out of them.

// RUN: %{ispc} %s --target=sse4-i32x4 -O2 --nowrap --woff --emit-llvm-text -o - | FileCheck %s

// REQUIRES: X86_ENABLED

// CHECK-LABEL: @mul_const___
// CHECK-NOT: mul <4 x i32>
// CHECK: mul nsw <4 x i32> %i, splat (i32 3)
// CHECK: ret <4 x float>
float mul_const(uniform float a[], int i) { return a[3 * i + 1]; }

// CHECK-LABEL: @add_inner___
// CHECK-NOT: add <4 x i32>
// CHECK: add nsw <4 x i32> %j, %i
// CHECK-NOT: mul <4 x i32>
// CHECK: mul nsw <4 x i32> %{{.*}}, splat (i32 3)
// CHECK: ret <4 x float>
float add_inner(uniform float a[], int i, int j) { return a[3 * (i + j) + 2]; }
