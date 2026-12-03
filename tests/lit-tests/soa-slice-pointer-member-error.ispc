// A varying access to a slice pointer member of an soa<> struct is an error:
// the member is stored as an array of the pointers and an array of the
// offsets, and the gather or scatter of it isn't supported.

// RUN: not %{ispc} %s --target=sse4-i32x4 --nowrap -o %t.o 2>&1 | FileCheck %s

// REQUIRES: X86_ENABLED

struct S {
    int x;
};
struct B {
    soa<8> S *p;
    int tag;
};
soa<4> B t[4];
soa<8> S a[8];

// CHECK: Error: Scattering a slice pointer member of an soa<> struct is not supported.
export void store() { t[programIndex].p = &a[programIndex]; }

// CHECK: Error: Gathering a slice pointer member of an soa<> struct is not supported.
export void load(uniform int out[]) { out[programIndex] = (t[programIndex].p == NULL) ? 1 : 0; }
