; The zext or sext of a vector index narrower than 32 bits is a linear
; sequence only if its lanes don't wrap in the narrow type: an add needs nuw
; for a zext and nsw for a sext. Otherwise the gather or scatter stays, and
; with them it becomes a vector load or store.
;
; RUN: %{ispc-opt} --target=avx2-i32x8 --passes=improve-memory-ops %s -o - | FileCheck %s
; REQUIRES: X86_ENABLED

declare <8 x i32> @__pseudo_gather_base_offsets64_i32(ptr, i32, <8 x i64>, <8 x i32>)
declare void @__pseudo_scatter_base_offsets64_i32(ptr, i32, <8 x i64>, <8 x i32>, <8 x i32>)
declare <8 x i32> @__masked_load_i32(ptr, <8 x i32>)
declare void @__pseudo_masked_store_i32(ptr, <8 x i32>, <8 x i32>)

; An i8 add without nuw may wrap: the zext stays a gather.
; CHECK-LABEL: define <8 x i32> @wrap_zext(
; CHECK: call <8 x i32> @__pseudo_gather_base_offsets64_i32
; CHECK: ret <8 x i32>
define <8 x i32> @wrap_zext(ptr %b, i8 %s) {
  %i = insertelement <8 x i8> poison, i8 %s, i64 0
  %u = shufflevector <8 x i8> %i, <8 x i8> poison, <8 x i32> zeroinitializer
  %x = add <8 x i8> %u, <i8 0, i8 1, i8 2, i8 3, i8 4, i8 5, i8 6, i8 7>
  %o = zext <8 x i8> %x to <8 x i64>
  %v = call <8 x i32> @__pseudo_gather_base_offsets64_i32(ptr %b, i32 4, <8 x i64> %o, <8 x i32> splat (i32 -1))
  ret <8 x i32> %v
}

; With nuw the zext is linear: a vector load.
; CHECK-LABEL: define <8 x i32> @nuw_zext(
; CHECK: load <8 x i32>
; CHECK: ret <8 x i32>
define <8 x i32> @nuw_zext(ptr %b, i8 %s) {
  %i = insertelement <8 x i8> poison, i8 %s, i64 0
  %u = shufflevector <8 x i8> %i, <8 x i8> poison, <8 x i32> zeroinitializer
  %x = add nuw <8 x i8> %u, <i8 0, i8 1, i8 2, i8 3, i8 4, i8 5, i8 6, i8 7>
  %o = zext <8 x i8> %x to <8 x i64>
  %v = call <8 x i32> @__pseudo_gather_base_offsets64_i32(ptr %b, i32 4, <8 x i64> %o, <8 x i32> splat (i32 -1))
  ret <8 x i32> %v
}

; nuw doesn't make the sext linear: 127 + 1 wraps to -128.
; CHECK-LABEL: define <8 x i32> @nuw_sext(
; CHECK: call <8 x i32> @__pseudo_gather_base_offsets64_i32
; CHECK: ret <8 x i32>
define <8 x i32> @nuw_sext(ptr %b, i8 %s) {
  %i = insertelement <8 x i8> poison, i8 %s, i64 0
  %u = shufflevector <8 x i8> %i, <8 x i8> poison, <8 x i32> zeroinitializer
  %x = add nuw <8 x i8> %u, <i8 0, i8 1, i8 2, i8 3, i8 4, i8 5, i8 6, i8 7>
  %o = sext <8 x i8> %x to <8 x i64>
  %v = call <8 x i32> @__pseudo_gather_base_offsets64_i32(ptr %b, i32 4, <8 x i64> %o, <8 x i32> splat (i32 -1))
  ret <8 x i32> %v
}

; With nsw the sext of an i16 is linear.
; CHECK-LABEL: define <8 x i32> @nsw_sext(
; CHECK: load <8 x i32>
; CHECK: ret <8 x i32>
define <8 x i32> @nsw_sext(ptr %b, i16 %s) {
  %i = insertelement <8 x i16> poison, i16 %s, i64 0
  %u = shufflevector <8 x i16> %i, <8 x i16> poison, <8 x i32> zeroinitializer
  %x = add nsw <8 x i16> %u, <i16 0, i16 1, i16 2, i16 3, i16 4, i16 5, i16 6, i16 7>
  %o = sext <8 x i16> %x to <8 x i64>
  %v = call <8 x i32> @__pseudo_gather_base_offsets64_i32(ptr %b, i32 4, <8 x i64> %o, <8 x i32> splat (i32 -1))
  ret <8 x i32> %v
}

; A trunc wraps by definition.
; CHECK-LABEL: define <8 x i32> @trunc_zext(
; CHECK: call <8 x i32> @__pseudo_gather_base_offsets64_i32
; CHECK: ret <8 x i32>
define <8 x i32> @trunc_zext(ptr %b, <8 x i32> %w) {
  %x = trunc <8 x i32> %w to <8 x i8>
  %o = zext <8 x i8> %x to <8 x i64>
  %v = call <8 x i32> @__pseudo_gather_base_offsets64_i32(ptr %b, i32 4, <8 x i64> %o, <8 x i32> splat (i32 -1))
  ret <8 x i32> %v
}

; Stores too: the scatter stays.
; CHECK-LABEL: define void @wrap_scatter(
; CHECK: call void @__pseudo_scatter_base_offsets64_i32
; CHECK: ret void
define void @wrap_scatter(ptr %b, i8 %s, <8 x i32> %val) {
  %i = insertelement <8 x i8> poison, i8 %s, i64 0
  %u = shufflevector <8 x i8> %i, <8 x i8> poison, <8 x i32> zeroinitializer
  %x = add <8 x i8> %u, <i8 0, i8 1, i8 2, i8 3, i8 4, i8 5, i8 6, i8 7>
  %o = zext <8 x i8> %x to <8 x i64>
  call void @__pseudo_scatter_base_offsets64_i32(ptr %b, i32 4, <8 x i64> %o, <8 x i32> %val, <8 x i32> splat (i32 -1))
  ret void
}

; And with nuw it is a vector store.
; CHECK-LABEL: define void @nuw_scatter(
; CHECK: store <8 x i32>
; CHECK: ret void
define void @nuw_scatter(ptr %b, i8 %s, <8 x i32> %val) {
  %i = insertelement <8 x i8> poison, i8 %s, i64 0
  %u = shufflevector <8 x i8> %i, <8 x i8> poison, <8 x i32> zeroinitializer
  %x = add nuw <8 x i8> %u, <i8 0, i8 1, i8 2, i8 3, i8 4, i8 5, i8 6, i8 7>
  %o = zext <8 x i8> %x to <8 x i64>
  call void @__pseudo_scatter_base_offsets64_i32(ptr %b, i32 4, <8 x i64> %o, <8 x i32> %val, <8 x i32> splat (i32 -1))
  ret void
}

; The constant lanes are read as the extension reads them: zero extended,
; <-4, -3, ..., 3> is 252..255, 0..3. The gather stays.
; CHECK-LABEL: define <8 x i32> @nuw_zext_negative_constant(
; CHECK: call <8 x i32> @__pseudo_gather_base_offsets64_i32
; CHECK: ret <8 x i32>
define <8 x i32> @nuw_zext_negative_constant(ptr %b, i8 %s) {
  %i = insertelement <8 x i8> poison, i8 %s, i64 0
  %u = shufflevector <8 x i8> %i, <8 x i8> poison, <8 x i32> zeroinitializer
  %x = add nuw <8 x i8> %u, <i8 -4, i8 -3, i8 -2, i8 -1, i8 0, i8 1, i8 2, i8 3>
  %o = zext <8 x i8> %x to <8 x i64>
  %v = call <8 x i32> @__pseudo_gather_base_offsets64_i32(ptr %b, i32 4, <8 x i64> %o, <8 x i32> splat (i32 -1))
  ret <8 x i32> %v
}

; Sign extended, <-4, -3, ..., 3> is linear: a vector load.
; CHECK-LABEL: define <8 x i32> @nsw_sext_negative_constant(
; CHECK: load <8 x i32>
; CHECK: ret <8 x i32>
define <8 x i32> @nsw_sext_negative_constant(ptr %b, i8 %s) {
  %i = insertelement <8 x i8> poison, i8 %s, i64 0
  %u = shufflevector <8 x i8> %i, <8 x i8> poison, <8 x i32> zeroinitializer
  %x = add nsw <8 x i8> %u, <i8 -4, i8 -3, i8 -2, i8 -1, i8 0, i8 1, i8 2, i8 3>
  %o = sext <8 x i8> %x to <8 x i64>
  %v = call <8 x i32> @__pseudo_gather_base_offsets64_i32(ptr %b, i32 4, <8 x i64> %o, <8 x i32> splat (i32 -1))
  ret <8 x i32> %v
}

; With nsw, the lanes that would wrap are poison: for s = -126, lanes 0 and 1.
; When they are off, the pointer is computed from the first lane that is on.
; CHECK-LABEL: define <8 x i32> @nsw_sext_masked(
; CHECK: @llvm.cttz
; CHECK: call <8 x i32> @__masked_load_i32
; CHECK: ret <8 x i32>
define <8 x i32> @nsw_sext_masked(ptr %b, i8 %s, <8 x i32> %mask) {
  %i = insertelement <8 x i8> poison, i8 %s, i64 0
  %u = shufflevector <8 x i8> %i, <8 x i8> poison, <8 x i32> zeroinitializer
  %x = add nsw <8 x i8> %u, <i8 -4, i8 -3, i8 -2, i8 -1, i8 0, i8 1, i8 2, i8 3>
  %o = sext <8 x i8> %x to <8 x i64>
  %v = call <8 x i32> @__pseudo_gather_base_offsets64_i32(ptr %b, i32 4, <8 x i64> %o, <8 x i32> %mask)
  ret <8 x i32> %v
}

; Without flags, no lane is poison: the bits of the or are known to be
; disjoint. An or never wraps, so lane 0 holds the offset that the lanes that
; are on imply for it and gives the pointer.
; CHECK-LABEL: define <8 x i32> @or_zext_masked(
; CHECK-NOT: @llvm.cttz
; CHECK: call <8 x i32> @__masked_load_i32
; CHECK: ret <8 x i32>
define <8 x i32> @or_zext_masked(ptr %b, i8 %s, <8 x i32> %mask) {
  %i = insertelement <8 x i8> poison, i8 %s, i64 0
  %u = shufflevector <8 x i8> %i, <8 x i8> poison, <8 x i32> zeroinitializer
  %a = and <8 x i8> %u, splat (i8 -8)
  %x = or <8 x i8> %a, <i8 0, i8 1, i8 2, i8 3, i8 4, i8 5, i8 6, i8 7>
  %o = zext <8 x i8> %x to <8 x i64>
  %v = call <8 x i32> @__pseudo_gather_base_offsets64_i32(ptr %b, i32 4, <8 x i64> %o, <8 x i32> %mask)
  ret <8 x i32> %v
}

; Only lane 2 is inserted: the other lanes of %u are poison, lane 0 too. The
; pointer is computed from the first lane that is on.
; CHECK-LABEL: define <8 x i32> @partial_uniform_masked(
; CHECK: @llvm.cttz
; CHECK: call <8 x i32> @__masked_load_i32
; CHECK: ret <8 x i32>
define <8 x i32> @partial_uniform_masked(ptr %b, i8 %s) {
  %u = insertelement <8 x i8> poison, i8 %s, i32 2
  %a = and <8 x i8> %u, splat (i8 -8)
  %x = or <8 x i8> %a, <i8 0, i8 1, i8 2, i8 3, i8 4, i8 5, i8 6, i8 7>
  %o = zext <8 x i8> %x to <8 x i64>
  %v = call <8 x i32> @__pseudo_gather_base_offsets64_i32(ptr %b, i32 4, <8 x i64> %o, <8 x i32> <i32 0, i32 0, i32 -1, i32 0, i32 0, i32 0, i32 0, i32 0>)
  ret <8 x i32> %v
}

; A zext of a sext isn't an extension of the narrow value: -1 is 0xFFFF.
; CHECK-LABEL: define <8 x i32> @zext_of_sext(
; CHECK: call <8 x i32> @__pseudo_gather_base_offsets64_i32
; CHECK: ret <8 x i32>
define <8 x i32> @zext_of_sext(ptr %b, i8 %s) {
  %i = insertelement <8 x i8> poison, i8 %s, i64 0
  %u = shufflevector <8 x i8> %i, <8 x i8> poison, <8 x i32> zeroinitializer
  %x = add nsw <8 x i8> %u, <i8 0, i8 1, i8 2, i8 3, i8 4, i8 5, i8 6, i8 7>
  %w = sext <8 x i8> %x to <8 x i16>
  %o = zext <8 x i16> %w to <8 x i64>
  %v = call <8 x i32> @__pseudo_gather_base_offsets64_i32(ptr %b, i32 4, <8 x i64> %o, <8 x i32> splat (i32 -1))
  ret <8 x i32> %v
}

; The trunc in a loop wraps: 248..255 + 4 is 252..255, 0..3 in the second
; iteration. The phi assumed linear isn't assumed uniform when the trunc is
; checked.
; CHECK-LABEL: define <8 x i32> @trunc_in_loop(
; CHECK: call <8 x i32> @__pseudo_gather_base_offsets64_i32
; CHECK: ret <8 x i32>
define <8 x i32> @trunc_in_loop(ptr %b) {
entry:
  br label %loop
loop:
  %o = phi <8 x i64> [<i64 248, i64 249, i64 250, i64 251, i64 252, i64 253, i64 254, i64 255>, %entry], [%next, %loop]
  %again = phi i1 [true, %entry], [false, %loop]
  %v = call <8 x i32> @__pseudo_gather_base_offsets64_i32(ptr %b, i32 4, <8 x i64> %o, <8 x i32> splat (i32 -1))
  %inc = add <8 x i64> %o, splat (i64 4)
  %wrap = trunc <8 x i64> %inc to <8 x i8>
  %next = zext <8 x i8> %wrap to <8 x i64>
  br i1 %again, label %loop, label %exit
exit:
  ret <8 x i32> %v
}

; A zext nneg reads its operand both as signed and as unsigned numbers, so the
; nuw of the i8 add shows that it is linear: a vector load.
; CHECK-LABEL: define <8 x i32> @zext_nneg_nuw(
; CHECK: load <8 x i32>
; CHECK-NOT: @__pseudo_gather
; CHECK: ret <8 x i32>
define <8 x i32> @zext_nneg_nuw(ptr %b, i8 %s) {
  %i = insertelement <8 x i8> poison, i8 %s, i64 0
  %u = shufflevector <8 x i8> %i, <8 x i8> poison, <8 x i32> zeroinitializer
  %x = add nuw <8 x i8> %u, <i8 0, i8 1, i8 2, i8 3, i8 4, i8 5, i8 6, i8 7>
  %o = zext nneg <8 x i8> %x to <8 x i64>
  %v = call <8 x i32> @__pseudo_gather_base_offsets64_i32(ptr %b, i32 4, <8 x i64> %o, <8 x i32> splat (i32 -1))
  ret <8 x i32> %v
}

; A conversion to float and back rounds: above 2^24, 2^24 + 124 + <0, 1, ...>
; becomes 2^24 + <124, 124, 126, 128, 128, 128, 130, 132>. The gather stays.
; CHECK-LABEL: define <8 x i32> @float_round_trip(
; CHECK: call <8 x i32> @__pseudo_gather_base_offsets64_i32
; CHECK: ret <8 x i32>
define <8 x i32> @float_round_trip(ptr %b, i32 %s) {
  %i = insertelement <8 x i32> poison, i32 %s, i64 0
  %u = shufflevector <8 x i32> %i, <8 x i32> poison, <8 x i32> zeroinitializer
  %x = add nsw <8 x i32> %u, <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %f = sitofp <8 x i32> %x to <8 x float>
  %y = fptosi <8 x float> %f to <8 x i32>
  %o = sext <8 x i32> %y to <8 x i64>
  %v = call <8 x i32> @__pseudo_gather_base_offsets64_i32(ptr %b, i32 4, <8 x i64> %o, <8 x i32> splat (i32 -1))
  ret <8 x i32> %v
}
