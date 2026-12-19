// An emulated gather with 32-bit offsets and a delta adds the scaled offsets
// and the delta before the address of each lane, so the scale isn't free
// there. Where the known bits of the offsets show that the 32-bit product
// doesn't wrap, the offsets take the scale. Offsets that may wrap keep it, as
// do offsets with the same delta in every lane, which is a displacement of
// the address of each lane.

// RUN: %{ispc} %s --arch=aarch64 --target=neon-i32x8 -O2 --nowrap --woff --dump-memory-plans -o /dev/null 2>&1 | FileCheck %s

// REQUIRES: ARM_ENABLED

// CHECK: gather-emulated-bounded-scale.ispc:[[#@LINE+3]]:23 {{.*}} -> gs-to-based: based __pseudo_gather_factored_base_offsets32_i32 scale=1 offsets=i32 delta=const
export void bounded(uniform int p[], uniform int q[], uniform int b) {
    uniform int *varying r = p + programIndex * (b & 127);
    q[programIndex] = *(r + programIndex);
}

// CHECK: gather-emulated-bounded-scale.ispc:[[#@LINE+3]]:23 {{.*}} -> gs-to-based: based __pseudo_gather_factored_base_offsets32_i32 scale=4 offsets=i32 delta=const
export void unbounded(uniform int p[], uniform int q[], uniform int b) {
    uniform int *varying r = p + programIndex * b;
    q[programIndex] = *(r + programIndex);
}

// CHECK: gather-emulated-bounded-scale.ispc:[[#@LINE+3]]:23 {{.*}} -> gs-to-based: based __pseudo_gather_factored_base_offsets32_i32 scale=4 offsets=i32 delta=const
export void no_delta(uniform int p[], uniform int q[], uniform int b) {
    uniform int *varying r = p + programIndex * (b & 127);
    q[programIndex] = *r;
}

// A negated index has no known high bits, and keeps the scale.
// CHECK: gather-emulated-bounded-scale.ispc:[[#@LINE+3]]:23 {{.*}} -> gs-to-based: based __pseudo_gather_factored_base_offsets32_i32 scale=4 offsets=i32 delta=const
export void negative(uniform int p[], uniform int q[], uniform int b) {
    uniform int *varying r = p + 1024 - programIndex * (b & 127);
    q[programIndex] = *(r + programIndex);
}

// The same delta in every lane.
struct S {
    int a, b;
};
// CHECK: gather-emulated-bounded-scale.ispc:[[#@LINE+2]]:23 {{.*}} -> gs-to-based: based __pseudo_gather_factored_base_offsets32_i32 scale=8 offsets=i32 delta=const
export void member(uniform S p[], uniform int q[], uniform int b) {
    q[programIndex] = p[programIndex * (b & 127)].b;
}
