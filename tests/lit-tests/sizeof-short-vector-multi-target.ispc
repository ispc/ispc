// The size of a uniform short vector depends on the target: its elements are
// padded to a number that depends on the data type width, as uniform int8<4>
// is 4 bytes on sse4-i32x4 and 8 on avx2-i16x16. A global initialized with
// such a size, alone or inside an array or struct, can't be shared by the
// targets of a multi-target compilation.

// RUN: %{ispc} %s -o %t.o --nowrap --target=avx2-i16x16 2>&1 | FileCheck %s -check-prefix=CHECK_SINGLE
// RUN: not %{ispc} %s -o %t.o --nowrap --target=sse4-i32x4,avx2-i16x16 2>&1 | FileCheck %s -check-prefix=CHECK_MULTI

// REQUIRES: X86_ENABLED

// CHECK_SINGLE-NOT: "plain"
// CHECK_SINGLE: Initializer for global variable "bsz" is a constant for single-target compilation but not for multi-target compilation.
// CHECK_SINGLE: Initializer for global variable "asz" is a constant for single-target compilation but not for multi-target compilation.
// CHECK_SINGLE: Initializer for global variable "ssz" is a constant for single-target compilation but not for multi-target compilation.
// CHECK_SINGLE-NOT: "plain"
// CHECK_MULTI-NOT: "plain"
// CHECK_MULTI: Initializer for global variable "bsz" is not a constant for multi-target compilation
// CHECK_MULTI: Initializer for global variable "asz" is not a constant for multi-target compilation
// CHECK_MULTI: Initializer for global variable "ssz" is not a constant for multi-target compilation
// CHECK_MULTI-NOT: "plain"

struct WithVector {
    uniform int8<4> v;
    uniform int tag;
};

struct Plain {
    uniform int8 a[4];
    uniform int tag;
};

uniform int bsz = sizeof(uniform bool<4>);
uniform int asz = sizeof(uniform int8<4>[2]);
uniform int ssz = sizeof(uniform WithVector);
uniform int plain = sizeof(uniform Plain);
