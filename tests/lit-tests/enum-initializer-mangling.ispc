// RUN: %{ispc} %s --target=host --nostdlib --nowrap --werror -O0 --emit-llvm-text -o - | FileCheck %s

template <typename T> noinline uniform int f(T x) { return 0; }

// The initializers instantiate f before each enum definition is complete.
enum { A, AS = sizeof(f(A)) };
enum { B, BS = sizeof(f(B)) };

export uniform int call_both() { return f(A) + f(B); }

// CHECK-DAG: define linkonce_odr i32 @f___unenum_5B_.A_5D____unenum_5B_.A_5D_(
// CHECK-DAG: define linkonce_odr i32 @f___unenum_5B_.B_5D____unenum_5B_.B_5D_(
