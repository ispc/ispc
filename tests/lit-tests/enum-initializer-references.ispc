// RUN: %{ispc} %s --target=host --nostdlib --emit-llvm-text -o - | FileCheck %s

enum Flags {
    UNINITIALIZED = 0,
    INITIALIZED = 2,
    NEXT,
    INVALID = UNINITIALIZED
};

enum {
    READ = 1,
    WRITE = 4,
    READ_WRITE = READ | WRITE,
    ALL = READ_WRITE | 8,
};

// CHECK-LABEL: @alias_value(
// CHECK: ret i32 0
export uniform int alias_value() {
    return INVALID;
}

// CHECK-LABEL: @implicit_value(
// CHECK: ret i32 3
export uniform int implicit_value() {
    return NEXT;
}

// CHECK-LABEL: @combined_value(
// CHECK: ret i32 13
export uniform int combined_value() {
    return ALL;
}
