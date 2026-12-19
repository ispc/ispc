// A load whose lane 0 is off, of b + <-4, -3, -2, -1>. With
// --wrap-signed-int the sum wraps by definition, and not only in lane 0: for
// b = INT_MIN + 1 the lanes that are on are INT_MAX - 1, INT_MAX and INT_MIN,
// whose addresses aren't consecutive, so the gather stays. Without it, the
// sum doesn't overflow, the lanes that are on are consecutive, and lane 0,
// which is smallest, gives the address.

// RUN: %{ispc} %s --target=sse4-i32x4 --addressing=64 --wrap-signed-int --nowrap -O2 --dump-memory-plans -o %t.o 2>&1 | FileCheck %s --check-prefix=WRAP
// RUN: %{ispc} %s --target=sse4-i32x4 --addressing=64 --nowrap -O2 --dump-memory-plans -o %t.o 2>&1 | FileCheck %s --check-prefix=NOWRAP

// REQUIRES: X86_ENABLED

// WRAP: lane0-negative-lanes.ispc:[[#@LINE+5]]:48 {{.*}}#1 __pseudo_gather_factored_base_offsets32_i8 -> keep
// WRAP-NOT: lane0-negative-lanes.ispc:[[#@LINE+4]]:48 {{.*}} -> gs-to-load-store
// NOWRAP: lane0-negative-lanes.ispc:[[#@LINE+3]]:48 {{.*}} -> gs-to-load-store: load {{.*}} pointer=lane0
// NOWRAP-NOT: pointer=first-on
export void f(uniform int8 p[], uniform int b, uniform int8 out[]) {
    if (programIndex != 0) out[programIndex] = p[b + programIndex - programCount];
}
