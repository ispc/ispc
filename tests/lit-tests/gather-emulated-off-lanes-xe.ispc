// With --opt=disable-gathers, Xe has no builtin for the factored gathers, so
// the compiler loads their lanes one by one, as on the x86 targets without
// gathers: the lanes that are off take the offset of a lane that is on (the
// last one, from the bits of the mask). When no lane is on, nothing is
// loaded. The module must still translate to SPIR-V
// (the extract at a variable index).

// RUN: %{ispc} %s --target=xehpg-x16 --arch=xe64 --opt=disable-gathers --nostdlib --nowrap -O2 --woff --emit-llvm-text -o - | FileCheck %s
// RUN: %{ispc} %s --target=xehpg-x16 --arch=xe64 --opt=disable-gathers --nostdlib -O2 --woff --emit-spirv -o %t.spv

// REQUIRES: XE_ENABLED

// CHECK-LABEL: @gather32___
// CHECK: [[ON:%.*]] = icmp sgt <16 x i32> %i, zeroinitializer
// CHECK: [[BITS:%.*]] = bitcast <16 x i1> [[ON]] to i16
// CHECK-NEXT: [[NONE:%.*]] = icmp eq i16 [[BITS]], 0
// CHECK-NEXT: br i1 [[NONE]], label %[[AFTER:[0-9]+]], label %[[GATHER:[0-9]+]]
// CHECK: [[GATHER]]:
// CHECK-NEXT: [[ZEROS:%.*]] = call {{.*}}i16 @llvm.ctlz.i16(i16 [[BITS]], i1 true)
// CHECK-NEXT: [[LAST:%.*]] = {{xor|sub}} i16 {{.*}}[[ZEROS]]
// CHECK-NEXT: [[LANE:%.*]] = zext {{.*}}i16 [[LAST]] to i32
// CHECK-NEXT: [[OFF:%.*]] = extractelement <16 x i32> %i, i32 [[LANE]]
// CHECK-NEXT: [[OFF1:%.*]] = insertelement <16 x i32> poison, i32 [[OFF]], i64 0
// CHECK-NEXT: [[SPLAT:%.*]] = shufflevector <16 x i32> [[OFF1]], <16 x i32> poison, <16 x i32> zeroinitializer
// CHECK-NEXT: [[OFFS:%.*]] = select <16 x i1> [[ON]], <16 x i32> %i, <16 x i32> [[SPLAT]]
// CHECK-NEXT: sext <16 x i32> [[OFFS]] to <16 x i64>
// CHECK: load i8
// CHECK: [[AFTER]]:
unmasked int8 gather32(uniform int8 p[], int i) {
    int8 v = 0;
    if (i > 0)
        v = p[i];
    return v;
}
