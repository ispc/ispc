// Test for issue #697: "union" is recognized as a keyword and reported as
// unsupported instead of producing a syntax error about an identifier.
//
// RUN: not %{ispc} %s --target=host --nowrap -o %t.o 2>&1 | FileCheck %s

// CHECK: 8:5: Error: "union" types are not supported yet.
struct Foo {
    union { float x; float y; };
};

// CHECK: 12:9: Error: "union" types are not supported yet.
typedef union { float f; int i; } U;

// CHECK: 15:1: Error: "union" types are not supported yet.
union V { float f; int i; };

// CHECK-NOT: syntax error, unexpected identifier
// CHECK-NOT: FATAL ERROR
