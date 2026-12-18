// A sizeof is a constant of its own type, so in a static initializer it is
// converted to the type of the variable as in a function: a size that
// doesn't fit is truncated, a floating point type takes its value rounded
// once, a bool is stored as a byte, and a short vector takes the size in
// every element. A cast of the sizeof converts it first, also inside braces
// and under the conversion to the variable's type, so a cast to a varying
// type doesn't give a constant of a uniform one.

// RUN: %{ispc} %s --target=avx2-i32x8 -O2 --nowrap --emit-llvm-text -o - | FileCheck %s
// RUN: %{ispc} %s --target=avx2-i32x8 -O2 --nowrap --addressing=64 -DA64 --emit-llvm-text -o - | FileCheck %s --check-prefixes=CHECK,A64
// RUN: not %{ispc} %s --target=avx2-i32x8 -O2 --nowrap -DERRORS -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR

// REQUIRES: X86_ENABLED

#ifdef ERRORS
// The errors in globals come first, then those in functions.
// ERR: [[@LINE+1]]:{{[0-9]+}}: Error: Initializer for global variable "varyingGlobal" must be a constant.
static uniform int varyingGlobal = {(varying int)sizeof(uniform int)};
uniform int varyingLocal() {
    // ERR: [[@LINE+1]]:{{[0-9]+}}: Error: Can't convert from type "const varying int32" to type "uniform int32"
    uniform int n = {(varying int)sizeof(uniform int)};
    return n;
}
uniform int varyingElement() {
    // ERR: [[@LINE+1]]:{{[0-9]+}}: Error: Can't convert from type "const varying int32" to type "uniform int32"
    uniform int a[2] = {(varying int)sizeof(uniform int), 1};
    return a[0];
}
#else
// The globals come first in the output.
uniform uint8 implicit8 = sizeof(uniform int8<256>);
// CHECK: @implicit8 = {{.*}}global i8 0

// 400 bytes: 144 in a uint8, the same in the initializer and in the function.
static uniform uint8 n = (uniform uint8)sizeof(uniform int[100]);
// CHECK-LABEL: define {{.*}}i8 @size_static
// CHECK: ret i8 -112
export uniform uint8 size_static() { return n; }
// CHECK-LABEL: define {{.*}}i8 @size_body
// CHECK: ret i8 -112
export uniform uint8 size_body() { return (uniform uint8)sizeof(uniform int[100]); }

// uniform int8<256> is 256 bytes: 0 in a uint8.
static uniform int nested = (uniform uint8)sizeof(uniform int8<256>);
// CHECK-LABEL: define {{.*}}i32 @size_nested
// CHECK: ret i32 0
export uniform int size_nested() { return nested; }
static uniform int braced = {(uniform uint8)sizeof(uniform int8<256>)};
// CHECK-LABEL: define {{.*}}i32 @size_braced
// CHECK: ret i32 0
export uniform int size_braced() { return braced; }
static uniform float bracedFloat = {(uniform uint8)sizeof(uniform int[100])};
// CHECK-LABEL: define {{.*}}float @size_braced_float
// CHECK: ret float 1.440000e+02
export uniform float size_braced_float() { return bracedFloat; }
static uniform int bracedBool = {(uniform bool)sizeof(uniform int)};
// CHECK-LABEL: define {{.*}}i32 @size_braced_bool
// CHECK: ret i32 1
export uniform int size_braced_bool() { return bracedBool; }

static uniform float f = (uniform float)sizeof(uniform int[100]);
// CHECK-LABEL: define {{.*}}float @size_float
// CHECK: ret float 4.000000e+02
export uniform float size_float() { return f; }

static uniform bool bt = (uniform bool)sizeof(uniform int);
static uniform bool bi = sizeof(uniform int);
// CHECK-LABEL: define {{.*}}i32 @size_bool_cast
// CHECK: ret i32 1
export uniform int size_bool_cast() { return (uniform int)bt; }
// CHECK-LABEL: define {{.*}}i32 @size_bool_implicit
// CHECK: ret i32 1
export uniform int size_bool_implicit() { return (uniform int)bi; }

static uniform int<4> v = sizeof(uniform int);
// CHECK-LABEL: define {{.*}}i32 @size_vector
// CHECK: ret i32 4
export uniform int size_vector() { return v[2]; }

static uniform int<4> vc = (uniform int<4>)(uniform uint8)sizeof(uniform int8<256>);
// CHECK-LABEL: define {{.*}}i32 @size_vector_cast
// CHECK: ret i32 0
export uniform int size_vector_cast() { return vc[2]; }

// A vector of three elements has a padding element.
static uniform int<3> v3 = sizeof(uniform double);
// CHECK-LABEL: define {{.*}}i32 @size_vector3
// CHECK: ret i32 8
export uniform int size_vector3() { return v3[2]; }

static uniform bool<4> bv = sizeof(uniform int);
// CHECK-LABEL: define {{.*}}i32 @size_bool_vector
// CHECK: ret i32 1
export uniform int size_bool_vector() { return (uniform int)bv[3]; }

#ifdef A64
// 2^53 + 2^29 + 1 bytes, just above the midpoint between two floats: rounded
// once it is 2^53 + 2^30, as in the function, and not 2^53, as when rounded
// to double first.
struct Big {
    uniform uint8 data[134217728][67108868];
    uniform uint8 c;
};
static uniform float big = (uniform float)sizeof(uniform Big);
// A64-LABEL: define {{.*}}i64 @size_big_static
// A64: ret i64 9007200328482816
export uniform uint64 size_big_static() { return (uniform uint64)big; }
// A64-LABEL: define {{.*}}i64 @size_big_body
// A64: ret i64 9007200328482816
export uniform uint64 size_big_body() { return (uniform uint64)(uniform float)sizeof(uniform Big); }
#endif
#endif
