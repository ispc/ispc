; SplitUniformLanes splits the extended index of a varying GEP into a uniform
; part, a scalar GEP at the index width, and constant lanes when the flags of
; the narrow arithmetic make the split exact: nsw below a sign extension (or
; a zext nneg), nuw below a zero extension; a disjoint or is both.
;
; RUN: %{ispc-opt} --target=avx2-i32x4 --passes=split-uniform-lanes %s -o - | FileCheck %s
; REQUIRES: X86_ENABLED

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"

; A foreach index times the 3 of a 12-byte element: sext(3 * (c + lane)).
; CHECK-LABEL: define <4 x ptr> @foreach_index(
; CHECK:      [[C:%.*]] = sext i32 %c to i64
; CHECK-NEXT: [[U:%.*]] = mul i64 [[C]], 3
; CHECK-NEXT: %g_uniform = getelementptr [4 x i8], ptr %p, i64 [[U]]
; CHECK-NEXT: %g = getelementptr [4 x i8], ptr %g_uniform, <4 x i64> <i64 0, i64 3, i64 6, i64 9>
; CHECK-NEXT: ret <4 x ptr> %g
define <4 x ptr> @foreach_index(ptr %p, i32 %c) {
  %ins = insertelement <4 x i32> poison, i32 %c, i32 0
  %s = shufflevector <4 x i32> %ins, <4 x i32> poison, <4 x i32> zeroinitializer
  %i = add nsw <4 x i32> %s, <i32 0, i32 1, i32 2, i32 3>
  %m = mul nsw <4 x i32> %i, splat (i32 3)
  %e = sext <4 x i32> %m to <4 x i64>
  %g = getelementptr [4 x i8], ptr %p, <4 x i64> %e
  ret <4 x ptr> %g
}

; The foreach index of the partial iteration is an or disjoint.
; CHECK-LABEL: define <4 x ptr> @disjoint_shl(
; CHECK:      [[C:%.*]] = sext i32 %c to i64
; CHECK-NEXT: [[U:%.*]] = mul i64 [[C]], 2
; CHECK-NEXT: %g_uniform = getelementptr [12 x i8], ptr %p, i64 [[U]]
; CHECK-NEXT: %g = getelementptr [12 x i8], ptr %g_uniform, <4 x i64> <i64 0, i64 2, i64 4, i64 6>
define <4 x ptr> @disjoint_shl(ptr %p, i32 %c) {
  %ins = insertelement <4 x i32> poison, i32 %c, i32 0
  %s = shufflevector <4 x i32> %ins, <4 x i32> poison, <4 x i32> zeroinitializer
  %i = or disjoint <4 x i32> %s, <i32 0, i32 1, i32 2, i32 3>
  %m = shl nuw nsw <4 x i32> %i, splat (i32 1)
  %e = sext <4 x i32> %m to <4 x i64>
  %g = getelementptr [12 x i8], ptr %p, <4 x i64> %e
  ret <4 x ptr> %g
}

; A zext nneg below the GEP is a sign extension of the nsw difference.
; CHECK-LABEL: define <4 x ptr> @sub_nneg(
; CHECK:      [[C:%.*]] = sext i32 %c to i64
; CHECK-NEXT: %g_uniform = getelementptr float, ptr %p, i64 [[C]]
; CHECK-NEXT: %g = getelementptr float, ptr %g_uniform, <4 x i64> <i64 0, i64 -1, i64 -2, i64 -3>
define <4 x ptr> @sub_nneg(ptr %p, i32 %c) {
  %ins = insertelement <4 x i32> poison, i32 %c, i32 0
  %s = shufflevector <4 x i32> %ins, <4 x i32> poison, <4 x i32> zeroinitializer
  %i = sub nsw <4 x i32> %s, <i32 0, i32 1, i32 2, i32 3>
  %e = zext nneg <4 x i32> %i to <4 x i64>
  %g = getelementptr float, ptr %p, <4 x i64> %e
  ret <4 x ptr> %g
}

; A zext of a nuw sum.
; CHECK-LABEL: define <4 x ptr> @zext_nuw(
; CHECK:      [[C:%.*]] = zext i32 %c to i64
; CHECK-NEXT: %g_uniform = getelementptr float, ptr %p, i64 [[C]]
; CHECK-NEXT: %g = getelementptr float, ptr %g_uniform, <4 x i64> <i64 0, i64 1, i64 2, i64 3>
define <4 x ptr> @zext_nuw(ptr %p, i32 %c) {
  %ins = insertelement <4 x i32> poison, i32 %c, i32 0
  %s = shufflevector <4 x i32> %ins, <4 x i32> poison, <4 x i32> zeroinitializer
  %i = add nuw <4 x i32> %s, <i32 0, i32 1, i32 2, i32 3>
  %e = zext <4 x i32> %i to <4 x i64>
  %g = getelementptr float, ptr %p, <4 x i64> %e
  ret <4 x ptr> %g
}

; A uniform part that is not a splat is computed on the scalars.
; CHECK-LABEL: define <4 x ptr> @uniform_product(
; CHECK:      [[R:%.*]] = mul nsw i32 %y, %w
; CHECK-NEXT: [[U:%.*]] = sext i32 [[R]] to i64
; CHECK-NEXT: %g_uniform = getelementptr float, ptr %p, i64 [[U]]
; CHECK-NEXT: %g = getelementptr float, ptr %g_uniform, <4 x i64> <i64 0, i64 1, i64 2, i64 3>
define <4 x ptr> @uniform_product(ptr %p, i32 %y, i32 %w) {
  %iy = insertelement <4 x i32> poison, i32 %y, i32 0
  %sy = shufflevector <4 x i32> %iy, <4 x i32> poison, <4 x i32> zeroinitializer
  %iw = insertelement <4 x i32> poison, i32 %w, i32 0
  %sw = shufflevector <4 x i32> %iw, <4 x i32> poison, <4 x i32> zeroinitializer
  %row = mul nsw <4 x i32> %sy, %sw
  %i = add nsw <4 x i32> %row, <i32 0, i32 1, i32 2, i32 3>
  %e = sext <4 x i32> %i to <4 x i64>
  %g = getelementptr float, ptr %p, <4 x i64> %e
  ret <4 x ptr> %g
}

; Without nsw the sum may wrap at 32 bits where the split doesn't: kept.
; CHECK-LABEL: define <4 x ptr> @no_nsw(
; CHECK:      %e = sext <4 x i32> %i to <4 x i64>
; CHECK-NEXT: %g = getelementptr float, ptr %p, <4 x i64> %e
define <4 x ptr> @no_nsw(ptr %p, i32 %c) {
  %ins = insertelement <4 x i32> poison, i32 %c, i32 0
  %s = shufflevector <4 x i32> %ins, <4 x i32> poison, <4 x i32> zeroinitializer
  %i = add <4 x i32> %s, <i32 0, i32 1, i32 2, i32 3>
  %e = sext <4 x i32> %i to <4 x i64>
  %g = getelementptr float, ptr %p, <4 x i64> %e
  ret <4 x ptr> %g
}

; nsw doesn't make a zext distribute: kept.
; CHECK-LABEL: define <4 x ptr> @zext_of_nsw(
; CHECK:      %e = zext <4 x i32> %i to <4 x i64>
; CHECK-NEXT: %g = getelementptr float, ptr %p, <4 x i64> %e
define <4 x ptr> @zext_of_nsw(ptr %p, i32 %c) {
  %ins = insertelement <4 x i32> poison, i32 %c, i32 0
  %s = shufflevector <4 x i32> %ins, <4 x i32> poison, <4 x i32> zeroinitializer
  %i = add nsw <4 x i32> %s, <i32 0, i32 1, i32 2, i32 3>
  %e = zext <4 x i32> %i to <4 x i64>
  %g = getelementptr float, ptr %p, <4 x i64> %e
  ret <4 x ptr> %g
}

; A varying part that is not a constant: kept.
; CHECK-LABEL: define <4 x ptr> @varying_part(
; CHECK:      %g = getelementptr float, ptr %p, <4 x i64> %e
define <4 x ptr> @varying_part(ptr %p, i32 %c, <4 x i32> %v) {
  %ins = insertelement <4 x i32> poison, i32 %c, i32 0
  %s = shufflevector <4 x i32> %ins, <4 x i32> poison, <4 x i32> zeroinitializer
  %i = add nsw <4 x i32> %s, %v
  %e = sext <4 x i32> %i to <4 x i64>
  %g = getelementptr float, ptr %p, <4 x i64> %e
  ret <4 x ptr> %g
}

; An index at the index width isn't extended: kept, the decoder splits it.
; CHECK-LABEL: define <4 x ptr> @full_width(
; CHECK:      %g = getelementptr float, ptr %p, <4 x i64> %i
define <4 x ptr> @full_width(ptr %p, i64 %c) {
  %ins = insertelement <4 x i64> poison, i64 %c, i32 0
  %s = shufflevector <4 x i64> %ins, <4 x i64> poison, <4 x i32> zeroinitializer
  %i = add nsw <4 x i64> %s, <i64 0, i64 1, i64 2, i64 3>
  %g = getelementptr float, ptr %p, <4 x i64> %i
  ret <4 x ptr> %g
}

; A narrow index, which the GEP sign extends.
; CHECK-LABEL: define <4 x ptr> @narrow_index(
; CHECK:      [[C:%.*]] = sext i32 %c to i64
; CHECK-NEXT: %g_uniform = getelementptr float, ptr %p, i64 [[C]]
; CHECK-NEXT: %g = getelementptr float, ptr %g_uniform, <4 x i64> <i64 0, i64 1, i64 2, i64 3>
define <4 x ptr> @narrow_index(ptr %p, i32 %c) {
  %ins = insertelement <4 x i32> poison, i32 %c, i32 0
  %s = shufflevector <4 x i32> %ins, <4 x i32> poison, <4 x i32> zeroinitializer
  %i = add nsw <4 x i32> %s, <i32 0, i32 1, i32 2, i32 3>
  %g = getelementptr float, ptr %p, <4 x i32> %i
  ret <4 x ptr> %g
}
