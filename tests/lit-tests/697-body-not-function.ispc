// A declaration with a body that is not a function is reported as an error
// instead of failing an assertion.
//
// RUN: not %{ispc} %s --target=host --nowrap -o %t.o 2>&1 | FileCheck %s

// CHECK: 8:5: Error: Declaration with a body is not a function.
int f() { return 0; }
int x { }

// CHECK: 11:5: Error: Declaration with a body is not a function.
int *p { }

// CHECK: 15:27: Error: Only function templates are supported.
// CHECK-NOT: Error
template <typename T> int y { }

// CHECK: 19:25: Error: Declaring function "foo" with a typedef'd function type is not supported.
typedef int F(int a);
template <typename T> F foo { return 1; }

// CHECK-NOT: Error
// CHECK-NOT: Assertion failed
