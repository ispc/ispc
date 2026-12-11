// Regression test for https://github.com/ispc/ispc/issues/4019
// A generic target in a multi-target list is reported as an error before any
// output is written.

// RUN: rm -rf %t && mkdir -p %t/out %t/empty
// RUN: not %{ispc} %s --target=avx2-i32x8,generic-i32x8 --nostdlib --nowrap -o %t/out/foo.o -h %t/out/foo.h 2>&1 | FileCheck %s --check-prefix=CHECK-MIXED
// RUN: not %{ispc} %s --target=generic-i32x4,generic-i32x8 --nostdlib --nowrap -o %t/out/foo.o -h %t/out/foo.h 2>&1 | FileCheck %s --check-prefix=CHECK-GENERIC
// RUN: diff -r %t/out %t/empty

// REQUIRES: X86_ENABLED

// CHECK-MIXED: Error: Generic target "generic-i32x8" can't be used when compiling for multiple targets.
// CHECK-GENERIC: Error: Generic target "generic-i32x4" can't be used when compiling for multiple targets.

export void f(uniform float a[]) { a[programIndex] += 1; }
