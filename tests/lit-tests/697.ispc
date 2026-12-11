// Test for issue #697: "union" is recognized as a keyword and reported as
// unsupported instead of producing a syntax error about an identifier.
//
// RUN: not %{ispc} %s --target=host --nowrap -o %t.o 2>&1 | FileCheck %s --implicit-check-not="Error:" --implicit-check-not="Assertion failed"

struct Foo {
    // The union is parsed as a struct, and anonymous struct members are not
    // supported, so the union is followed by a syntax error.
    // CHECK: 697.ispc:[[@LINE+2]]:5: Error: "union" types are not supported yet.
    // CHECK: 697.ispc:[[@LINE+1]]:32: Error: syntax error, unexpected ';'.
    union { float x; float y; };
};

// CHECK: 697.ispc:[[@LINE+1]]:9: Error: "union" types are not supported yet.
typedef union { float f; int i; } U;

// CHECK: 697.ispc:[[@LINE+1]]:1: Error: "union" types are not supported yet.
union V { float f; int i; };
