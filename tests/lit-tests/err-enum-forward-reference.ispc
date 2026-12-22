// RUN: not %{ispc} %s --target=host --nostdlib --nowrap --emit-llvm-text -o - 2>&1 | FileCheck %s

// CHECK: Error: Undeclared symbol "SECOND".
enum Flags {
    FIRST = SECOND,
    SECOND = 2
};
