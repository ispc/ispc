// A conversion through floating point may round the lanes of an index, so the
// lanes of (int)(float16)(b + programIndex) - b aren't known to be
// consecutive: the access stays a gather, not a load of consecutive elements.

// RUN: %{ispc} %s --target=avx2-i32x8 --nowrap -O2 --dump-memory-plans -o %t.o 2>&1 | FileCheck %s

// REQUIRES: X86_ENABLED

// CHECK: linear-fp-cast.ispc:[[#@LINE+4]]:{{.*}} -> gs-to-based:
// CHECK-NOT: linear-fp-cast.ispc:[[#@LINE+3]]:{{.*}} gs-to-load-store
export uniform int f(uniform uintptr_t addr, uniform int b) {
    uniform int *uniform p = (uniform int *uniform)addr;
    int v = p[(int)(float16)(b + programIndex) - b];
    return extract(v, 1);
}
