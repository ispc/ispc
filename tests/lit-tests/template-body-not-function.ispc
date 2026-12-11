// A template declaration with a body that cannot be a function template
// reports an error instead of failing an assertion.
//
// RUN: not %{ispc} %s --target=host --nowrap -o %t.o 2>&1 | FileCheck %s --implicit-check-not="Error:" --implicit-check-not="Assertion failed"

// CHECK: template-body-not-function.ispc:[[@LINE+1]]:27: Error: Only function templates are supported.
template <typename T> int y { }

// CHECK: template-body-not-function.ispc:[[@LINE+2]]:25: Error: Declaring function "foo" with a typedef'd function type is not supported.
typedef int F(int a);
template <typename T> F foo { return 1; }
