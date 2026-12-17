// Varying elements behind a uniform pointer need only element alignment.
// RUN: %{ispc} %s --target=avx2-i32x8 --nostdlib --nowrap --emit-llvm-text -o - | FileCheck %s
// RUN: %{ispc} %s --target=avx2-i32x8 --nostdlib --nowrap --opt=force-aligned-memory --emit-llvm-text -o - | FileCheck %s --check-prefix=ALIGNED
// REQUIRES: X86_ENABLED

enum E { A, B };

// CHECK: load <8 x i32>, ptr %p, align 4
// ALIGNED: load <8 x i32>, ptr %p, align 32
varying E load_enum(varying E *uniform p) { return *p; }

// CHECK: load <8 x {{i64|ptr}}>, ptr %p, align 8
// ALIGNED: load <8 x {{i64|ptr}}>, ptr %p, align 32
varying float *varying load_ptr(varying float *varying *uniform p) { return *p; }

// --opt=force-aligned-memory doesn't claim more than the alignment of the vector.
// CHECK: load <8 x i16>, ptr %p, align 2
// ALIGNED: load <8 x i16>, ptr %p, align 16
varying int16 load_short(varying int16 *uniform p) { return *p; }

// A struct of varying values is aligned as the largest element of its members.
struct S {
    int8 a;
    float<3> b;
};

// CHECK: load %v8_varying_S, ptr %p, align 4
// ALIGNED: load %v8_varying_S, ptr %p, align 32
varying S load_struct(varying S *uniform p) { return *p; }
