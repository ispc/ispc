// A global whose initializer is the address of another global is copied to
// the dispatch module of a multi-target compilation, also when it is
// declared before that global or the other global is only declared here.

// RUN: %{ispc} %s --target=sse4-i32x4,avx2-i32x8 -O0 --nowrap --emit-llvm-text -o %t.ll
// RUN: FileCheck %s --input-file=%t.ll

// REQUIRES: X86_ENABLED

// CHECK-DAG: @x = global i32 5
// CHECK-DAG: @p = global ptr @x
// CHECK-DAG: @arr = global [4 x i32] [i32 1, i32 2, i32 3, i32 4]
// CHECK-DAG: @pa = global ptr @arr
// CHECK-DAG: @e = external global i32
// CHECK-DAG: @pe = global ptr @e
// CHECK-NOT: @unused

extern uniform int *uniform p;
extern uniform int *uniform pa;
uniform int x = 5;
uniform int arr[4] = {1, 2, 3, 4};
uniform int *uniform p = &x;
uniform int *uniform pa = arr;

extern uniform int e;
extern uniform int unused;
uniform int *uniform pe = &e;

export uniform int sum() { return *p + *pa + *pe; }
