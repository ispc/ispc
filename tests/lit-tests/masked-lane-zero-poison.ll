; A gather whose offsets are uniform or linear for the lanes that are on
; becomes a scalar load and broadcast or a vector load. Lane 0 may be off,
; and then its offset may be poison or have wrapped while those of the lanes
; that are on haven't. So the pointer comes from lane 0 only if lane 0 is
; known to be on, or if its offset follows from those of the lanes that are
; on: the offsets hold one value in every lane, are a constant, or add to
; such a value a uniform value or a constant that is smallest in lane 0,
; with the flags that keep lane 0 defined and, for 32-bit offsets that are
; extended to 64 bits, unwrapped; a negative addend needs lane 0 to be
; non-negative. Otherwise the pointer comes from the first lane that is on.
; A gather or scatter whose mask is all off is removed, and the scalar load of a
; broadcast whose mask may be all off is masked by whether any lane is on.
;
; RUN: %{ispc-opt} --target=avx2-i32x8 --passes=improve-memory-ops %s -o - | FileCheck %s
; REQUIRES: X86_ENABLED

declare <8 x i32> @__pseudo_gather_base_offsets64_i32(ptr, i32, <8 x i64>, <8 x i32>)
declare <8 x i32> @__pseudo_gather_base_offsets32_i32(ptr, i32, <8 x i32>, <8 x i32>)
declare <8 x i32> @__masked_load_i32(ptr, <8 x i32>)
declare void @__pseudo_scatter_base_offsets64_i32(ptr, i32, <8 x i64>, <8 x i32>, <8 x i32>)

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

; A broadcast holds the same value in every lane: lane 0 is used. The mask may
; be all off, when the gather reads nothing, so the scalar load is masked by
; whether any lane is on, which its sign bit tells.
; CHECK-LABEL: define <8 x i32> @broadcast(
; CHECK-NOT: @llvm.cttz
; CHECK: [[LANES:%.*]] = icmp slt <8 x i32> %mask, zeroinitializer
; CHECK: [[ANY:%.*]] = call i1 @llvm.vector.reduce.or.v8i1(<8 x i1> [[LANES]])
; CHECK: [[ON:%.*]] = insertelement <1 x i1> poison, i1 [[ANY]], i64 0
; CHECK: call <1 x i32> @llvm.masked.load.v1i32.p0({{.*}}<1 x i1> [[ON]], <1 x i32> poison)
; CHECK: ret <8 x i32>
define <8 x i32> @broadcast(ptr %b, i64 %s, <8 x i32> %mask) {
  %i = insertelement <8 x i64> poison, i64 %s, i64 0
  %u = shufflevector <8 x i64> %i, <8 x i64> poison, <8 x i32> zeroinitializer
  %v = call <8 x i32> @__pseudo_gather_base_offsets64_i32(ptr %b, i32 4, <8 x i64> %u, <8 x i32> %mask)
  ret <8 x i32> %v
}

; A splat of lane 2 of a vector holds one value in every lane, too: lane 0 is
; used.
; CHECK-LABEL: define <8 x i32> @broadcast_lane2(
; CHECK-NOT: @llvm.cttz
; CHECK: call <1 x i32> @llvm.masked.load.v1i32.p0(
; CHECK: ret <8 x i32>
define <8 x i32> @broadcast_lane2(ptr %b, <8 x i64> %x, <8 x i32> %mask) {
  %u = shufflevector <8 x i64> %x, <8 x i64> poison, <8 x i32> splat (i32 2)
  %v = call <8 x i32> @__pseudo_gather_base_offsets64_i32(ptr %b, i32 4, <8 x i64> %u, <8 x i32> %mask)
  ret <8 x i32> %v
}

; Lane 2 of the mask is known to be on, so the scalar load isn't masked.
; CHECK-LABEL: define <8 x i32> @broadcast_lane_on(
; CHECK-NOT: @llvm.masked.load
; CHECK: load i32, ptr
; CHECK: ret <8 x i32>
define <8 x i32> @broadcast_lane_on(ptr %b, i64 %s, <8 x i32> %m) {
  %i = insertelement <8 x i64> poison, i64 %s, i64 0
  %u = shufflevector <8 x i64> %i, <8 x i64> poison, <8 x i32> zeroinitializer
  %mask = or <8 x i32> %m, <i32 0, i32 0, i32 -1, i32 0, i32 0, i32 0, i32 0, i32 0>
  %v = call <8 x i32> @__pseudo_gather_base_offsets64_i32(ptr %b, i32 4, <8 x i64> %u, <8 x i32> %mask)
  ret <8 x i32> %v
}

; Lane 0 of the shuffle mask is poison: so is lane 0 of the offsets, which
; aren't a splat. The gather stays.
; CHECK-LABEL: define <8 x i32> @broadcast_poison_mask(
; CHECK: call <8 x i32> @__pseudo_gather_base_offsets64_i32
; CHECK: ret <8 x i32>
define <8 x i32> @broadcast_poison_mask(ptr %b, <8 x i64> %x, <8 x i32> %mask) {
  %u = shufflevector <8 x i64> %x, <8 x i64> poison, <8 x i32> <i32 poison, i32 2, i32 2, i32 2, i32 2, i32 2, i32 2, i32 2>
  %v = call <8 x i32> @__pseudo_gather_base_offsets64_i32(ptr %b, i32 4, <8 x i64> %u, <8 x i32> %mask)
  ret <8 x i32> %v
}

; Lane 0 of the add is s + 0, which doesn't overflow: it is defined, and
; gives the pointer.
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

; The 32-bit add has no nsw: for adj = INT_MIN - 8, lane 0 wraps to INT_MAX
; while lanes 1..7 are INT_MIN..INT_MIN + 6. Extended, the lanes aren't
; linear, and the gather stays.
; CHECK-LABEL: define <8 x i32> @wrap_after_narrow_zext(
; CHECK-NOT: @__masked_load_i32
; CHECK: call <8 x i32> @__pseudo_gather_base_offsets64_i32(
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

; For s = -2^29, lane 0 of (s + <0, 1, ...>) << 2 overflows and is poison, but
; lane 1 doesn't. The pointer comes from the first lane that is on.
; CHECK-LABEL: define <8 x i32> @nsw_shl(
; CHECK: @llvm.cttz
; CHECK: call <8 x i32> @__masked_load_i32
; CHECK: ret <8 x i32>
define <8 x i32> @nsw_shl(ptr %b, i32 %s, <8 x i32> %mask) {
  %i = insertelement <8 x i32> poison, i32 %s, i64 0
  %u = shufflevector <8 x i32> %i, <8 x i32> poison, <8 x i32> zeroinitializer
  %x = add nsw <8 x i32> %u, <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %y = shl nsw <8 x i32> %x, splat (i32 2)
  %v = call <8 x i32> @__pseudo_gather_base_offsets32_i32(ptr %b, i32 1, <8 x i32> %y, <8 x i32> %mask)
  ret <8 x i32> %v
}

; The mask has lane 0 on: lane 0 isn't poison, and gives the pointer.
; CHECK-LABEL: define <8 x i32> @lane0_on(
; CHECK-NOT: @llvm.cttz
; CHECK: call <8 x i32> @__masked_load_i32
; CHECK: ret <8 x i32>
define <8 x i32> @lane0_on(ptr %b, i32 %s) {
  %i = insertelement <8 x i32> poison, i32 %s, i64 0
  %u = shufflevector <8 x i32> %i, <8 x i32> poison, <8 x i32> zeroinitializer
  %x = add nsw <8 x i32> %u, <i32 -1, i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6>
  %v = call <8 x i32> @__pseudo_gather_base_offsets32_i32(ptr %b, i32 4, <8 x i32> %x, <8 x i32> <i32 -1, i32 0, i32 -1, i32 0, i32 0, i32 0, i32 0, i32 0>)
  ret <8 x i32> %v
}

; For s = INT_MIN, lane 0 of s + <-1, 0, ...> overflows and is poison, but
; the lanes that are on may not be. The pointer comes from the first lane that
; is on k: its byte offset 4 * (s + k - 1) is computed at 64 bits before 4 * k
; is subtracted, since for k = 1 the subtraction wraps at 32 bits.
; CHECK-LABEL: define <8 x i32> @nsw_lane0_overflow(
; CHECK: %offsets_wide = sext <8 x i32> %x to <8 x i64>
; CHECK: %scaled_wide = mul <8 x i64> %offsets_wide, splat (i64 4)
; CHECK: %on = icmp slt <8 x i32> %mask, zeroinitializer
; CHECK: %first_on = call i8 @llvm.cttz.i8(i8 %on_bits, i1 false)
; CHECK: %first_on_lane = and i8 %first_on, 7
; CHECK: %lane_offset = extractelement <8 x i64> %scaled_wide, i64 %first_on_lane_cast
; CHECK: %lane_delta = mul i64 %first_on_lane_cast, 4
; CHECK: %first_offset = sub i64 %lane_offset, %lane_delta
; CHECK: getelementptr i8, ptr %b, i64 %first_offset
; CHECK: call <8 x i32> @__masked_load_i32
; CHECK: ret <8 x i32>
define <8 x i32> @nsw_lane0_overflow(ptr %b, i32 %s, <8 x i32> %mask) {
  %i = insertelement <8 x i32> poison, i32 %s, i64 0
  %u = shufflevector <8 x i32> %i, <8 x i32> poison, <8 x i32> zeroinitializer
  %x = add nsw <8 x i32> %u, <i32 -1, i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6>
  %v = call <8 x i32> @__pseudo_gather_base_offsets32_i32(ptr %b, i32 4, <8 x i32> %x, <8 x i32> %mask)
  ret <8 x i32> %v
}

; For s = -1, lane 0 of the zext nneg is poison, as -4 is negative, but lanes
; 1 to 7 aren't. The pointer comes from the first lane that is on.
; CHECK-LABEL: define <8 x i32> @zext_nneg_shl(
; CHECK: @llvm.cttz
; CHECK: call <8 x i32> @__masked_load_i32
; CHECK: ret <8 x i32>
define <8 x i32> @zext_nneg_shl(ptr %b, i32 %s, <8 x i32> %mask) {
  %i = insertelement <8 x i32> poison, i32 %s, i64 0
  %u = shufflevector <8 x i32> %i, <8 x i32> poison, <8 x i32> zeroinitializer
  %x = add nsw <8 x i32> %u, <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %y = shl nsw <8 x i32> %x, splat (i32 2)
  %o = zext nneg <8 x i32> %y to <8 x i64>
  %v = call <8 x i32> @__pseudo_gather_base_offsets64_i32(ptr %b, i32 1, <8 x i64> %o, <8 x i32> %mask)
  ret <8 x i32> %v
}

; The 32-bit offsets of a foreach loop, s + <0, 1, ...> with nsw: lane 0 is
; s, which neither overflows nor wraps when it is extended to 64 bits, and
; gives the pointer.
; CHECK-LABEL: define <8 x i32> @nsw_i32_offsets32(
; CHECK-NOT: @llvm.cttz
; CHECK: call <8 x i32> @__masked_load_i32
; CHECK: ret <8 x i32>
define <8 x i32> @nsw_i32_offsets32(ptr %b, i32 %s, <8 x i32> %mask) {
  %i = insertelement <8 x i32> poison, i32 %s, i64 0
  %u = shufflevector <8 x i32> %i, <8 x i32> poison, <8 x i32> zeroinitializer
  %x = add nsw <8 x i32> %u, <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %v = call <8 x i32> @__pseudo_gather_base_offsets32_i32(ptr %b, i32 4, <8 x i32> %x, <8 x i32> %mask)
  ret <8 x i32> %v
}

; Without nsw, for s = INT_MAX - 1, lane 0 of s + <1, 2, ...> is INT_MAX while
; lanes 1 to 7 wrap to INT_MIN and up: extended to 64 bits, the offsets
; aren't linear, and the gather stays.
; CHECK-LABEL: define <8 x i32> @no_nsw_extended(
; CHECK-NOT: @__masked_load_i32
; CHECK: call <8 x i32> @__pseudo_gather_base_offsets32_i32(
; CHECK: ret <8 x i32>
define <8 x i32> @no_nsw_extended(ptr %b, i32 %s, <8 x i32> %mask) {
  %i = insertelement <8 x i32> poison, i32 %s, i64 0
  %u = shufflevector <8 x i32> %i, <8 x i32> poison, <8 x i32> zeroinitializer
  %x = add <8 x i32> %u, <i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8>
  %v = call <8 x i32> @__pseudo_gather_base_offsets32_i32(ptr %b, i32 4, <8 x i32> %x, <8 x i32> %mask)
  ret <8 x i32> %v
}

; With nuw and nsw, 1 + <127, 128, ...> overflows as a signed i8 in lane 0
; only: lane 0 is poison. The constant has a negative lane, and the pointer
; comes from the first lane that is on.
; CHECK-LABEL: define <8 x i32> @nuw_nsw_i8(
; CHECK: @llvm.cttz
; CHECK: call <8 x i32> @__masked_load_i32
; CHECK: ret <8 x i32>
define <8 x i32> @nuw_nsw_i8(ptr %b, i8 %s, <8 x i32> %mask) {
  %i = insertelement <8 x i8> poison, i8 %s, i64 0
  %u = shufflevector <8 x i8> %i, <8 x i8> poison, <8 x i32> zeroinitializer
  %x = add nuw nsw <8 x i8> %u, <i8 127, i8 128, i8 129, i8 130, i8 131, i8 132, i8 133, i8 134>
  %o = zext <8 x i8> %x to <8 x i64>
  %v = call <8 x i32> @__pseudo_gather_base_offsets64_i32(ptr %b, i32 4, <8 x i64> %o, <8 x i32> %mask)
  ret <8 x i32> %v
}

; The varying counter of a loop, like that of a foreach loop's tail, starts at
; <1, 2, ...> and grows with nuw nsw: lane 0 is non-negative, and the -1 of
; a[i - 1] can't make it overflow. Lane 0 gives the pointer.
; CHECK-LABEL: define <8 x i32> @minus_one_nonneg_phi(
; CHECK-NOT: @llvm.cttz
; CHECK: call <8 x i32> @__masked_load_i32
; CHECK: ret <8 x i32>
define <8 x i32> @minus_one_nonneg_phi(ptr %b, i32 %n, <8 x i32> %mask) {
entry:
  br label %loop
loop:
  %i = phi <8 x i32> [ <i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7, i32 8>, %entry ], [ %inext, %loop ]
  %k = phi i32 [ 0, %entry ], [ %knext, %loop ]
  %x = add nsw <8 x i32> %i, splat (i32 -1)
  %v = call <8 x i32> @__pseudo_gather_base_offsets32_i32(ptr %b, i32 4, <8 x i32> %x, <8 x i32> %mask)
  %inext = add nuw nsw <8 x i32> %i, splat (i32 8)
  %knext = add i32 %k, 1
  %again = icmp ult i32 %knext, %n
  br i1 %again, label %loop, label %exit
exit:
  ret <8 x i32> %v
}

; The same counter from <-1, 0, ...>: lane 0 may be negative, and for INT_MIN
; the -1 makes it overflow. The pointer comes from the first lane that is on.
; CHECK-LABEL: define <8 x i32> @minus_one_signed_phi(
; CHECK: @llvm.cttz
; CHECK: call <8 x i32> @__masked_load_i32
; CHECK: ret <8 x i32>
define <8 x i32> @minus_one_signed_phi(ptr %b, i32 %n, <8 x i32> %mask) {
entry:
  br label %loop
loop:
  %i = phi <8 x i32> [ <i32 -1, i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6>, %entry ], [ %inext, %loop ]
  %k = phi i32 [ 0, %entry ], [ %knext, %loop ]
  %x = add nsw <8 x i32> %i, splat (i32 -1)
  %v = call <8 x i32> @__pseudo_gather_base_offsets32_i32(ptr %b, i32 4, <8 x i32> %x, <8 x i32> %mask)
  %inext = add nsw <8 x i32> %i, splat (i32 8)
  %knext = add i32 %k, 1
  %again = icmp ult i32 %knext, %n
  br i1 %again, label %loop, label %exit
exit:
  ret <8 x i32> %v
}

; A uniform row offset %w of any sign is added to i + <0, 1, ...>, as in the
; tail of a foreach loop over a row. Lane 0 of i + <0, 1, ...> is i, a counter
; that starts at 0 and grows with nsw along every way back into the loop: it
; is non-negative, so the add can't make lane 0 alone wrap downwards, and
; upwards it wraps only if every lane does. Lane 0 gives the pointer.
; CHECK-LABEL: define <8 x i32> @uniform_addend(
; CHECK-NOT: @llvm.cttz
; CHECK: call <8 x i32> @__masked_load_i32
; CHECK: ret <8 x i32>
define <8 x i32> @uniform_addend(ptr %b, i32 %w, i32 %n, <8 x i32> %mask) {
entry:
  br label %head
head:
  %i = phi i32 [ 0, %entry ], [ %inext, %latch ], [ %inext, %skip ]
  %si = insertelement <8 x i32> poison, i32 %i, i64 0
  %u = shufflevector <8 x i32> %si, <8 x i32> poison, <8 x i32> zeroinitializer
  %x = add nuw nsw <8 x i32> %u, <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %sw = insertelement <8 x i32> poison, i32 %w, i64 0
  %ws = shufflevector <8 x i32> %sw, <8 x i32> poison, <8 x i32> zeroinitializer
  %y = add nsw <8 x i32> %x, %ws
  %v = call <8 x i32> @__pseudo_gather_base_offsets32_i32(ptr %b, i32 4, <8 x i32> %y, <8 x i32> %mask)
  %inext = add nsw i32 %i, 8
  %again = icmp slt i32 %inext, %n
  br i1 %again, label %latch, label %exit
latch:
  %odd = icmp eq i32 %inext, 64
  br i1 %odd, label %head, label %skip
skip:
  br label %head
exit:
  ret <8 x i32> %v
}

; The same with a start s of any sign: for s + w = INT_MIN - 1, lane 0
; overflows and is poison, but lane 1 doesn't. The pointer comes from the
; first lane that is on.
; CHECK-LABEL: define <8 x i32> @uniform_addend_signed(
; CHECK: @llvm.cttz
; CHECK: call <8 x i32> @__masked_load_i32
; CHECK: ret <8 x i32>
define <8 x i32> @uniform_addend_signed(ptr %b, i32 %s, i32 %w, <8 x i32> %mask) {
  %si = insertelement <8 x i32> poison, i32 %s, i64 0
  %u = shufflevector <8 x i32> %si, <8 x i32> poison, <8 x i32> zeroinitializer
  %x = add nsw <8 x i32> %u, <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %sw = insertelement <8 x i32> poison, i32 %w, i64 0
  %ws = shufflevector <8 x i32> %sw, <8 x i32> poison, <8 x i32> zeroinitializer
  %y = add nsw <8 x i32> %x, %ws
  %v = call <8 x i32> @__pseudo_gather_base_offsets32_i32(ptr %b, i32 4, <8 x i32> %y, <8 x i32> %mask)
  ret <8 x i32> %v
}

; Without nsw, for s = INT_MIN, lane 0 of s + <-1, 0, ...> wraps to INT_MAX
; while lane 1 doesn't: the gather stays.
; CHECK-LABEL: define <8 x i32> @no_nsw(
; CHECK-NOT: @__masked_load_i32
; CHECK: call <8 x i32> @__pseudo_gather_base_offsets32_i32(
; CHECK: ret <8 x i32>
define <8 x i32> @no_nsw(ptr %b, i32 %s, <8 x i32> %mask) {
  %i = insertelement <8 x i32> poison, i32 %s, i64 0
  %u = shufflevector <8 x i32> %i, <8 x i32> poison, <8 x i32> zeroinitializer
  %x = add <8 x i32> %u, <i32 -1, i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6>
  %v = call <8 x i32> @__pseudo_gather_base_offsets32_i32(ptr %b, i32 4, <8 x i32> %x, <8 x i32> %mask)
  ret <8 x i32> %v
}

; The known bits of the mask say that lane 0 is on, as for the mask of the
; last iteration of a foreach loop: lane 0 gives the pointer.
; CHECK-LABEL: define <8 x i32> @lane0_known_on(
; CHECK-NOT: @llvm.cttz
; CHECK: call <8 x i32> @__masked_load_i32
; CHECK: ret <8 x i32>
define <8 x i32> @lane0_known_on(ptr %b, i32 %s, <8 x i32> %m) {
  %mask = or <8 x i32> %m, <i32 -1, i32 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 0>
  %i = insertelement <8 x i32> poison, i32 %s, i64 0
  %u = shufflevector <8 x i32> %i, <8 x i32> poison, <8 x i32> zeroinitializer
  %x = add nsw <8 x i32> %u, <i32 -1, i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6>
  %v = call <8 x i32> @__pseudo_gather_base_offsets32_i32(ptr %b, i32 4, <8 x i32> %x, <8 x i32> %mask)
  ret <8 x i32> %v
}

; The offsets s + <0, 1, ...> + w of a foreach loop's tail, with a start s and
; an offset w of any sign: lane 0 alone may overflow. But the mask is s + <0,
; 1, ...> < end, or no lane at all as the tail of a foreach loop may have: if
; any lane is on, lane 0 is, and it is the first lane that is on. Lane 0 gives
; the pointer.
; CHECK-LABEL: define <8 x i32> @tail_mask(
; CHECK-NOT: @llvm.cttz
; CHECK: call <8 x i32> @__masked_load_i32
; CHECK: ret <8 x i32>
define <8 x i32> @tail_mask(ptr %b, i32 %s, i32 %w, i32 %e, i1 %t, <8 x i32> %other) {
entry:
  %si = insertelement <8 x i32> poison, i32 %s, i64 0
  %u = shufflevector <8 x i32> %si, <8 x i32> poison, <8 x i32> zeroinitializer
  %sw = insertelement <8 x i32> poison, i32 %w, i64 0
  %ws = shufflevector <8 x i32> %sw, <8 x i32> poison, <8 x i32> zeroinitializer
  %x = add nsw <8 x i32> %u, <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %y = add nsw <8 x i32> %x, %ws
  %se = insertelement <8 x i32> poison, i32 %e, i64 0
  %end = shufflevector <8 x i32> %se, <8 x i32> poison, <8 x i32> zeroinitializer
  %c = icmp slt <8 x i32> %x, %end
  %m = sext <8 x i1> %c to <8 x i32>
  br i1 %t, label %tail, label %skip
skip:
  br label %tail
tail:
  %mask = phi <8 x i32> [ %m, %entry ], [ zeroinitializer, %skip ]
  %v = call <8 x i32> @__pseudo_gather_base_offsets32_i32(ptr %b, i32 4, <8 x i32> %y, <8 x i32> %mask)
  ret <8 x i32> %v
}

; The mask may also be another mask, for which nothing is known: the pointer
; comes from the first lane that is on.
; CHECK-LABEL: define <8 x i32> @tail_mask_other(
; CHECK: @llvm.cttz
; CHECK: ret <8 x i32>
define <8 x i32> @tail_mask_other(ptr %b, i32 %s, i32 %w, i32 %e, i1 %t, <8 x i32> %other) {
entry:
  %si = insertelement <8 x i32> poison, i32 %s, i64 0
  %u = shufflevector <8 x i32> %si, <8 x i32> poison, <8 x i32> zeroinitializer
  %sw = insertelement <8 x i32> poison, i32 %w, i64 0
  %ws = shufflevector <8 x i32> %sw, <8 x i32> poison, <8 x i32> zeroinitializer
  %x = add nsw <8 x i32> %u, <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %y = add nsw <8 x i32> %x, %ws
  %se = insertelement <8 x i32> poison, i32 %e, i64 0
  %end = shufflevector <8 x i32> %se, <8 x i32> poison, <8 x i32> zeroinitializer
  %c = icmp slt <8 x i32> %x, %end
  %m = sext <8 x i1> %c to <8 x i32>
  br i1 %t, label %tail, label %skip
skip:
  br label %tail
tail:
  %mask = phi <8 x i32> [ %m, %entry ], [ %other, %skip ]
  %v = call <8 x i32> @__pseudo_gather_base_offsets32_i32(ptr %b, i32 4, <8 x i32> %y, <8 x i32> %mask)
  ret <8 x i32> %v
}

; s + <0, 1, ...> > end holds for the greatest lanes first: lane 0 may be off
; while lane 1 is on. The pointer comes from the first lane that is on.
; CHECK-LABEL: define <8 x i32> @mask_greater(
; CHECK: @llvm.cttz
; CHECK: ret <8 x i32>
define <8 x i32> @mask_greater(ptr %b, i32 %s, i32 %w, i32 %e) {
  %si = insertelement <8 x i32> poison, i32 %s, i64 0
  %u = shufflevector <8 x i32> %si, <8 x i32> poison, <8 x i32> zeroinitializer
  %sw = insertelement <8 x i32> poison, i32 %w, i64 0
  %ws = shufflevector <8 x i32> %sw, <8 x i32> poison, <8 x i32> zeroinitializer
  %x = add nsw <8 x i32> %u, <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %y = add nsw <8 x i32> %x, %ws
  %se = insertelement <8 x i32> poison, i32 %e, i64 0
  %end = shufflevector <8 x i32> %se, <8 x i32> poison, <8 x i32> zeroinitializer
  %c = icmp sgt <8 x i32> %x, %end
  %m = sext <8 x i1> %c to <8 x i32>
  %v = call <8 x i32> @__pseudo_gather_base_offsets32_i32(ptr %b, i32 4, <8 x i32> %y, <8 x i32> %m)
  ret <8 x i32> %v
}

; With samesign, lane 0 of the comparison is poison if s and end differ in
; sign, also when lane 1 is on: the pointer comes from the first lane that is
; on.
; CHECK-LABEL: define <8 x i32> @mask_samesign(
; CHECK: @llvm.cttz
; CHECK: ret <8 x i32>
define <8 x i32> @mask_samesign(ptr %b, i32 %s, i32 %w, i32 %e) {
  %si = insertelement <8 x i32> poison, i32 %s, i64 0
  %u = shufflevector <8 x i32> %si, <8 x i32> poison, <8 x i32> zeroinitializer
  %sw = insertelement <8 x i32> poison, i32 %w, i64 0
  %ws = shufflevector <8 x i32> %sw, <8 x i32> poison, <8 x i32> zeroinitializer
  %x = add nsw <8 x i32> %u, <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %y = add nsw <8 x i32> %x, %ws
  %se = insertelement <8 x i32> poison, i32 %e, i64 0
  %end = shufflevector <8 x i32> %se, <8 x i32> poison, <8 x i32> zeroinitializer
  %c = icmp samesign ult <8 x i32> %x, %end
  %m = sext <8 x i1> %c to <8 x i32>
  %v = call <8 x i32> @__pseudo_gather_base_offsets32_i32(ptr %b, i32 4, <8 x i32> %y, <8 x i32> %m)
  ret <8 x i32> %v
}

; Constant offsets, here multiplied by the scale, are linear in every lane:
; lane 0 gives the pointer.
; CHECK-LABEL: define <8 x i32> @constant_offsets(
; CHECK-NOT: @llvm.cttz
; CHECK: call <8 x i32> @__masked_load_i32
; CHECK: ret <8 x i32>
define <8 x i32> @constant_offsets(ptr %b, <8 x i32> %mask) {
  %v = call <8 x i32> @__pseudo_gather_base_offsets32_i32(ptr %b, i32 4, <8 x i32> <i32 3, i32 4, i32 5, i32 6, i32 7, i32 8, i32 9, i32 10>, <8 x i32> %mask)
  ret <8 x i32> %v
}

; No lane is on: the gather is removed rather than turned into a load and
; broadcast from lane 0.
; CHECK-LABEL: define <8 x i32> @all_off(
; CHECK-NOT: load
; CHECK-NOT: @__pseudo_gather
; CHECK: ret <8 x i32> poison
define <8 x i32> @all_off(ptr %b, i64 %s) {
  %i = insertelement <8 x i64> poison, i64 %s, i64 0
  %u = shufflevector <8 x i64> %i, <8 x i64> poison, <8 x i32> zeroinitializer
  %v = call <8 x i32> @__pseudo_gather_base_offsets64_i32(ptr %b, i32 4, <8 x i64> %u, <8 x i32> zeroinitializer)
  ret <8 x i32> %v
}

; A scatter whose mask is all off is removed, too.
; CHECK-LABEL: define void @all_off_scatter(
; CHECK-NOT: store
; CHECK-NOT: @__pseudo_scatter
; CHECK: ret void
define void @all_off_scatter(ptr %b, i64 %s, <8 x i32> %x) {
  %i = insertelement <8 x i64> poison, i64 %s, i64 0
  %u = shufflevector <8 x i64> %i, <8 x i64> poison, <8 x i32> zeroinitializer
  %o = add <8 x i64> %u, <i64 0, i64 1, i64 2, i64 3, i64 4, i64 5, i64 6, i64 7>
  call void @__pseudo_scatter_base_offsets64_i32(ptr %b, i32 4, <8 x i64> %o, <8 x i32> %x, <8 x i32> zeroinitializer)
  ret void
}
