// Varying pointers made from uniform pointers keep the folds that their
// integer form has: the broadcast of a pointer is the broadcast of its
// integer, so the scalar folds apply.

// RUN: %{ispc} %s --target=avx2-i32x8 --nostdlib -O2 --emit-llvm-text -o - | FileCheck %s

// REQUIRES: X86_ENABLED

// The difference of a pointer and the same pointer plus 5 is 5.
// CHECK-LABEL: @diff___
// CHECK-NEXT: allocas:
// CHECK-NEXT: ret <8 x i32> splat (i32 5)
unmasked int diff(uniform int *uniform p) {
    uniform int *varying q = p;
    q += 5;
    return q - p;
}

// Every lane calls the same function from the table: one call, no loop over
// the distinct pointers of the lanes.
typedef int (*F)(int);
// CHECK-LABEL: @table_call___
// CHECK-NOT: cttz
// CHECK: [[F:%[^ ]+]] = inttoptr i64 %{{[^ ]+}} to ptr
// CHECK: call <8 x i32> [[F]](
// CHECK-NOT: cttz
// CHECK: {{^}}}
int table_call(uniform F *uniform t, uniform int i, int x) { return t[(varying int)i](x); }

// The difference of a select of two pointers and one of them is the select
// of the difference of the pointers and zero.
// CHECK-LABEL: @select_diff___
// CHECK-NOT: blend
// CHECK: sub {{i64|<8 x i64>}}
// CHECK: select <8 x i1> %{{[^ ]+}}, <8 x i8> %{{[^ ]+}}, <8 x i8> zeroinitializer
// CHECK-NEXT: ret <8 x i8>
unmasked int8 select_diff(bool c, uniform int8 *uniform a, uniform int8 *uniform b) { return (int8)((c ? a : b) - a); }
