// A template declaration with a body that cannot be a function template
// reports an error instead of failing an assertion, also when a function
// template with the same name was declared before.
//
// RUN: not %{ispc} %s --target=host --nowrap -o %t.o 2>&1 | FileCheck %s --implicit-check-not="Error:" --implicit-check-not="Assertion failed"

// CHECK: template-body-not-function.ispc:[[@LINE+1]]:27: Error: Only function templates are supported.
template <typename T> int y { }

template <typename T> int z(int a);
// CHECK: template-body-not-function.ispc:[[@LINE+1]]:27: Error: Only function templates are supported.
template <typename T> int z { }

typedef int F(int a);

// CHECK: template-body-not-function.ispc:[[@LINE+1]]:25: Error: Declaring function "foo" with a typedef'd function type is not supported.
template <typename T> F foo { return 1; }

template <typename T> int bar(int a);
// CHECK: template-body-not-function.ispc:[[@LINE+1]]:25: Error: Declaring function "bar" with a typedef'd function type is not supported.
template <typename T> F bar { return 1; }

// The parameters of a template whose declaration failed are still declared in
// its body, so the body reports no other errors.
// CHECK: template-body-not-function.ispc:[[@LINE+1]]:30: Error: Illegal to specify vector size of 0.
template <typename T> int<0> baz(int a) { return a; }
