// A constant initializer of an aggregate is built in its storage type, in
// which a bool is a byte: the elements given, the ones left out, which are
// zero, and the padding of a short vector.

// RUN: %{ispc} %s --target=avx2-i32x8 -O2 --nowrap --emit-llvm-text -o - | FileCheck %s
// RUN: %{ispc} %s --target=sse4-i32x4 -O2 --nowrap --emit-llvm-text -o - | FileCheck %s

// REQUIRES: X86_ENABLED

struct S {
    uniform int n;
    uniform bool flag;
};
// CHECK: @omitted = {{.*}}global %v{{[0-9]+}}_uniform_S { i32 144, i8 0 }
uniform S omitted = {144};

struct A {
    uniform bool a[3];
    uniform int n;
};
// CHECK: @omittedElements = {{.*}}global %v{{[0-9]+}}_uniform_A { [3 x i8] c"\FF\00\00", i32 0 }
uniform A omittedElements = {{true}};

// CHECK: @shortVector = {{.*}}global <4 x i8> <i8 -1, i8 0, i8 0, i8 poison>
uniform bool<3> shortVector = {true, false};

// CHECK: @varyingVector = {{.*}}global [2 x <{{4|8}} x i8>] [<{{4|8}} x i8> splat (i8 -1), <{{4|8}} x i8> zeroinitializer]
varying bool<2> varyingVector = {true, false};
