// Lanes 0 and 3 of the index are phis of different blocks, which may take
// their values from different predecessors. They aren't proven equal: the
// lanes are loaded one by one, and the compiler doesn't abort.

// RUN: %{ispc} %s --target=sse4-i32x4 -O2 --nowrap --woff --emit-llvm-text -o - | FileCheck %s

// REQUIRES: X86_ENABLED

extern "C" uniform int foo(uniform int x);

// CHECK-LABEL: define void @test(
// CHECK-NOT: load <4 x i32>
// CHECK: ret void
export void test(uniform int p[], uniform int q[], uniform int x, uniform int c, uniform int out[]) {
    uniform int u = c > 0 ? foo(1) : foo(2);
    uniform int v = x > 0 ? foo(3) : foo(4);
    int i = insert(insert((varying int)0, 0, u), 3, v);
    uniform int *varying a = c ? p + i : q + i;
    out[programIndex] = *a;
}
