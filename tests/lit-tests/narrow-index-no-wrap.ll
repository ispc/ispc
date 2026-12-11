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
