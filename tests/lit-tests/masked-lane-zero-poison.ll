; A gather whose offsets are uniform or linear for the lanes that are on
; becomes a scalar load and broadcast or a vector load. The pointer comes from
; lane 0, unless lane 0 may be off and poison while the lanes that are on
; aren't: then it comes from the first lane that is on. Lane 0 may be poison
; when nothing is inserted in it, or when a flag of a value narrower than 32
; bits, or an exact, holds in some lanes but not in others.
;
; RUN: %{ispc-opt} --target=avx2-i32x8 --passes=improve-memory-ops %s -o - | FileCheck %s
; REQUIRES: X86_ENABLED

declare <8 x i32> @__pseudo_gather_base_offsets64_i32(ptr, i32, <8 x i64>, <8 x i32>)
declare <8 x i32> @__masked_load_i32(ptr, <8 x i32>)

; Lanes 2 and 3 are inserted, with and without nuw: lane 3 may be poison while
; lane 2, which is on, isn't. Lane 0 is poison.
; CHECK-LABEL: define <8 x i32> @partial_flagged(
; CHECK: @llvm.cttz
; CHECK: call <8 x i32> @__masked_load_i32
; CHECK: ret <8 x i32>
define <8 x i32> @partial_flagged(ptr %b, i8 %s) {
  %plain = add i8 %s, 8
  %flagged = add nuw i8 %s, 8
  %lane2 = insertelement <8 x i8> poison, i8 %plain, i32 2
  %u = insertelement <8 x i8> %lane2, i8 %flagged, i32 3
  %a = and <8 x i8> %u, splat (i8 -8)
  %x = or <8 x i8> %a, <i8 0, i8 1, i8 2, i8 3, i8 4, i8 5, i8 6, i8 7>
  %o = zext <8 x i8> %x to <8 x i64>
  %v = call <8 x i32> @__pseudo_gather_base_offsets64_i32(ptr %b, i32 4, <8 x i64> %o, <8 x i32> <i32 0, i32 0, i32 -1, i32 0, i32 0, i32 0, i32 0, i32 0>)
  ret <8 x i32> %v
}

; 65 >> 3 isn't exact: lane 0 of %u is poison, and the other lanes are 8.
; CHECK-LABEL: define <8 x i32> @uniform_exact(
; CHECK: @llvm.cttz
; CHECK: call <8 x i32> @__masked_load_i32
; CHECK: ret <8 x i32>
define <8 x i32> @uniform_exact(ptr %b) {
  %u = lshr exact <8 x i8> <i8 65, i8 64, i8 64, i8 64, i8 64, i8 64, i8 64, i8 64>, splat (i8 3)
  %a = and <8 x i8> %u, splat (i8 -8)
  %x = or <8 x i8> %a, <i8 0, i8 1, i8 2, i8 3, i8 4, i8 5, i8 6, i8 7>
  %o = zext <8 x i8> %x to <8 x i64>
  %v = call <8 x i32> @__pseudo_gather_base_offsets64_i32(ptr %b, i32 4, <8 x i64> %o, <8 x i32> <i32 0, i32 0, i32 -1, i32 0, i32 0, i32 0, i32 0, i32 0>)
  ret <8 x i32> %v
}

; All the offsets are equal where they aren't poison: a scalar load from the
; offset of the first lane that is on.
; CHECK-LABEL: define <8 x i32> @broadcast_partial(
; CHECK: @llvm.cttz
; CHECK: %lane_offset = extractelement <8 x i64> %u
; CHECK: load i32, ptr
; CHECK-NOT: @__pseudo_gather
; CHECK: ret <8 x i32>
define <8 x i32> @broadcast_partial(ptr %b, i64 %s) {
  %plain = add i64 %s, 8
  %flagged = add nuw i64 %s, 8
  %lane2 = insertelement <8 x i64> poison, i64 %plain, i32 2
  %u = insertelement <8 x i64> %lane2, i64 %flagged, i32 3
  %v = call <8 x i32> @__pseudo_gather_base_offsets64_i32(ptr %b, i32 1, <8 x i64> %u, <8 x i32> <i32 0, i32 0, i32 -1, i32 0, i32 0, i32 0, i32 0, i32 0>)
  ret <8 x i32> %v
}

; With all the lanes on, the offset of lane 0 is used: it is poison, as nothing
; is inserted in it, and so is the access of lane 0.
; CHECK-LABEL: define <8 x i32> @broadcast_partial_all_on(
; CHECK-NOT: @llvm.cttz
; CHECK: getelementptr i8, ptr %b, i64 poison
; CHECK: load i32, ptr
; CHECK: ret <8 x i32>
define <8 x i32> @broadcast_partial_all_on(ptr %b, i64 %s) {
  %plain = add i64 %s, 8
  %flagged = add nuw i64 %s, 8
  %lane2 = insertelement <8 x i64> poison, i64 %plain, i32 2
  %u = insertelement <8 x i64> %lane2, i64 %flagged, i32 3
  %v = call <8 x i32> @__pseudo_gather_base_offsets64_i32(ptr %b, i32 1, <8 x i64> %u, <8 x i32> splat (i32 -1))
  ret <8 x i32> %v
}

; A broadcast holds the same value in every lane: lane 0 is used.
; CHECK-LABEL: define <8 x i32> @broadcast(
; CHECK-NOT: @llvm.cttz
; CHECK: load i32, ptr
; CHECK: ret <8 x i32>
define <8 x i32> @broadcast(ptr %b, i64 %s, <8 x i32> %mask) {
  %i = insertelement <8 x i64> poison, i64 %s, i64 0
  %u = shufflevector <8 x i64> %i, <8 x i64> poison, <8 x i32> zeroinitializer
  %v = call <8 x i32> @__pseudo_gather_base_offsets64_i32(ptr %b, i32 4, <8 x i64> %u, <8 x i32> %mask)
  ret <8 x i32> %v
}

; The nsw of a 32-bit index is assumed to hold in every lane, by the rules of
; addresses: lane 0 is used.
; CHECK-LABEL: define <8 x i32> @nsw_i32(
; CHECK-NOT: @llvm.cttz
; CHECK: call <8 x i32> @__masked_load_i32
; CHECK: ret <8 x i32>
define <8 x i32> @nsw_i32(ptr %b, i32 %s, <8 x i32> %mask) {
  %i = insertelement <8 x i32> poison, i32 %s, i64 0
  %u = shufflevector <8 x i32> %i, <8 x i32> poison, <8 x i32> zeroinitializer
  %x = add nsw <8 x i32> %u, <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %o = sext <8 x i32> %x to <8 x i64>
  %v = call <8 x i32> @__pseudo_gather_base_offsets64_i32(ptr %b, i32 4, <8 x i64> %o, <8 x i32> %mask)
  ret <8 x i32> %v
}

; The i8 lanes of a <4 x i16> splat are its low and high bytes in turn: %u
; isn't uniform, nor %x linear. The gather stays.
; CHECK-LABEL: define <8 x i32> @bitcast_lanes(
; CHECK: call <8 x i32> @__pseudo_gather_base_offsets64_i32
; CHECK: ret <8 x i32>
define <8 x i32> @bitcast_lanes(ptr %b, i16 %s) {
  %i = insertelement <4 x i16> poison, i16 %s, i32 0
  %splat = shufflevector <4 x i16> %i, <4 x i16> poison, <4 x i32> zeroinitializer
  %u = bitcast <4 x i16> %splat to <8 x i8>
  %a = and <8 x i8> %u, splat (i8 -8)
  %x = or <8 x i8> %a, <i8 0, i8 1, i8 2, i8 3, i8 4, i8 5, i8 6, i8 7>
  %o = zext <8 x i8> %x to <8 x i64>
  %v = call <8 x i32> @__pseudo_gather_base_offsets64_i32(ptr %b, i32 4, <8 x i64> %o, <8 x i32> splat (i32 -1))
  ret <8 x i32> %v
}

; The 32-bit add has no nsw: for adj = INT_MIN - 8, lane 0, which is off,
; wraps to INT_MAX while lanes 1..7 are INT_MIN..INT_MIN + 6. The pointer is
; computed from the first lane that is on.
; CHECK-LABEL: define <8 x i32> @wrap_after_narrow_zext(
; CHECK: @llvm.cttz
; CHECK: call <8 x i32> @__masked_load_i32
; CHECK: ret <8 x i32>
define <8 x i32> @wrap_after_narrow_zext(ptr %b, i8 %s, i32 %adj) {
  %i = insertelement <8 x i8> poison, i8 %s, i64 0
  %u = shufflevector <8 x i8> %i, <8 x i8> poison, <8 x i32> zeroinitializer
  %a = and <8 x i8> %u, splat (i8 -16)
  %x = or disjoint <8 x i8> %a, <i8 8, i8 9, i8 10, i8 11, i8 12, i8 13, i8 14, i8 15>
  %z = zext <8 x i8> %x to <8 x i32>
  %j = insertelement <8 x i32> poison, i32 %adj, i64 0
  %adjs = shufflevector <8 x i32> %j, <8 x i32> poison, <8 x i32> zeroinitializer
  %k = add <8 x i32> %adjs, %z
  %o = sext <8 x i32> %k to <8 x i64>
  %v = call <8 x i32> @__pseudo_gather_base_offsets64_i32(ptr %b, i32 4, <8 x i64> %o, <8 x i32> <i32 0, i32 -1, i32 -1, i32 -1, i32 -1, i32 -1, i32 -1, i32 -1>)
  ret <8 x i32> %v
}
