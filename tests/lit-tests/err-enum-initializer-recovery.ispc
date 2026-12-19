// RUN: not %{ispc} %s --target=host --nostdlib --nowrap --emit-llvm-text -o - 2>&1 | FileCheck %s --implicit-check-not=Error:

// CHECK: Error: syntax error
enum { FIRST = 1, SECOND = ;
enum { FIRST = 2 };
