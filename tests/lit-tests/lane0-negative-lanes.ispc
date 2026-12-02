// A load whose lane 0 is off takes its address from lane 0 only if lane 0
// can't wrap before the other lanes: a uniform value plus constants whose
// lane 0 is the smallest and not negative. The constants are compared as
// signed values: b + <-4, -3, -2, -1> wraps in lane 0 for b = INT_MIN + 3
// while the lanes that are on don't, so the address comes from the first lane
// that is on. The sum wraps with --wrap-signed-int; without it, the sum is
// split at 64 bits into b and the constants, and lane 0 doesn't wrap.

// RUN: %{ispc} %s --target=sse4-i32x4 --addressing=64 --wrap-signed-int --nowrap -O2 --dump-memory-plans -o %t.o 2>&1 | FileCheck %s

// REQUIRES: X86_ENABLED

// CHECK: lane0-negative-lanes.ispc:[[#@LINE+2]]:{{.*}} -> gs-to-load-store: load {{.*}} pointer=first-on
export void f(uniform int8 p[], uniform int b, uniform int8 out[]) {
    if (programIndex != 0) out[programIndex] = p[b + programIndex - programCount];
}
