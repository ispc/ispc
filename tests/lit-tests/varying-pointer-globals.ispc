// Globals that hold varying pointers are emitted with the layout of vectors of
// pointer-sized integers: LLVM 23 and later can't emit a global vector of
// null pointers.

// RUN: %{ispc} %s --target=avx2-i32x8 --nowrap -O2 --emit-asm -o - | FileCheck %s
// RUN: %{ispc} %s --target=avx2-i32x8 --nowrap -O2 -o %t.o
// RUN: %{ispc} %s --target=avx2-i32x8 --nowrap -O2 --emit-llvm -o %t.bc
// RUN: %{ispc} %s --target=avx2-i32x8 --nowrap -O0 --emit-llvm-text -o - | FileCheck %s --check-prefix=IR
// RUN: %{ispc} %s --target=avx2-i32x8 --nowrap -O2 --emit-llvm-text -o - | FileCheck %s --check-prefix=FOLD
// RUN: %{ispc} %s --target=avx1-i32x8,avx2-i32x8 --nowrap -O2 -o %t-multi.o -h %t-multi.h
// RUN: nm %t-multi.o | FileCheck %s --check-prefix=MULTI

// REQUIRES: X86_ENABLED && LINUX_HOST

struct S {
    void *varying p;
    int a;
};

uniform int x;
void *varying gnull;
void *varying garr[2] = {0, 0};
uniform S gs = {0, 1};
void *varying gx = (void *)&x;
__attribute__((aligned(8))) extern void *varying gext;
export uniform int lowbits() { return (uniform int64)&gext & 31; }

// IR: @gnull = global <8 x i64> zeroinitializer
// IR: @garr = global [2 x <8 x i64>] zeroinitializer
// IR: @gs = global { <8 x i64>, i32 } { <8 x i64> zeroinitializer, i32 1 }
// IR: @gx = global <8 x i64> <i64 ptrtoint (ptr @x to i64),
// An extern declaration keeps its alignment, which says what may be assumed
// of the address.
// IR: @gext = external global <8 x i64>, align 8{{$}}

// The dispatch object of a multi-target compilation defines them.
// MULTI-DAG: {{[BDb]}} gnull
// MULTI-DAG: {{[BDd]}} gx

// CHECK-LABEL: gnull:
// CHECK-NEXT: .zero 64
// CHECK-LABEL: garr:
// CHECK-NEXT: .zero 128
// CHECK-LABEL: gs:
// CHECK-NEXT: .zero 64
// CHECK-NEXT: .long 1
// CHECK-LABEL: gx:
// CHECK-COUNT-8: .quad x
export void f(uniform int a[]) {
    a[programIndex] = (int)(gnull == 0) + (int)(garr[1] == 0) + (int)(gs.p == 0) + (int)(gx == (void *)&x);
}

// The optimizer sees them as integers before it runs, so a load from a
// constant one folds: the call through a constant varying function pointer
// becomes a direct call, inlined here.
typedef float (*FuncType)(float);
static float twice(float a) { return 2 * a; }
// FOLD-LABEL: define {{.*}}void @call_const(
// FOLD-NOT: call
// FOLD: ret void
export void call_const(uniform float a[]) {
    static FuncType fp = twice;
    a[programIndex] = fp(a[programIndex]);
}
