// An unused extern "C" declaration with the name of a local helper of the
// target bitcode isn't an unresolved builtin: the local definition can't
// resolve it, and the module doesn't need it.

// RUN: %{ispc} %s --target=xehpg-x16 --arch=xe64 --emit-llvm-text --nowrap -o - | FileCheck %s
// REQUIRES: XE_ENABLED

// CHECK-NOT: Unresolved symbol
// CHECK: define {{.*}}@f(

extern "C" void convertmask_i1_i8_16();
task void f() {}
