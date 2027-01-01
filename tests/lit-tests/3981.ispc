// A second --target replaces the first list instead of adding to it.
// RUN: %{ispc} %s --target=avx2-i32x16 --target=sse2-i32x8 --nostdlib --nowrap -o %t.o 2>&1 | FileCheck %s
// RUN: %{ispc} %s --target=avx2-i32x16 --target sse2-i32x8 --nostdlib --nowrap -o %t.o 2>&1 | FileCheck %s

// REQUIRES: X86_ENABLED

// CHECK: Warning: Overwriting previous --target with --target=sse2-i32x8. Use a comma-separated list for multiple targets.

uniform int x;
