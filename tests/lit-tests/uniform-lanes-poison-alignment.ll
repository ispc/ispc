; The lanes of an insert chain are the same where they are defined, but a lane
; may be poison where the others aren't: sub nuw 0, %x is poison unless %x is
; 0, and sub 0, %x isn't. Known bits hold only where a value is defined, so the
; alignment that makes (u + <0, ..., 7>) >> 3 the same in all lanes is checked
; in every lane, not only in lane 0. A gather with lane 0 off keeps reading
; ((-x + 1) >> 3) and ((-x + 2) >> 3), which differ for x = 2.
;
; RUN: %{ispc-opt} --target=avx2-i32x8 --passes=improve-memory-ops %s -o - | FileCheck %s
; REQUIRES: X86_ENABLED

declare <8 x i32> @__pseudo_gather_base_offsets64_i32(ptr, i32, <8 x i64>, <8 x i32>)
declare <8 x i32> @__pseudo_gather_base_offsets32_i32(ptr, i32, <8 x i32>, <8 x i32>)
declare <8 x i32> @__masked_load_i32(ptr, <8 x i32>)

; CHECK-LABEL: define <8 x i32> @poison_lane_zero(
; CHECK: call <8 x i32> @__pseudo_gather_base_offsets64_i32(ptr %b, i32 4, <8 x i64> %o,
define <8 x i32> @poison_lane_zero(ptr %b, i64 %x) {
  %flagged = sub nuw i64 0, %x
  %plain = sub i64 0, %x
  %l0 = insertelement <8 x i64> poison, i64 %flagged, i32 0
  %l1 = insertelement <8 x i64> %l0, i64 %plain, i32 1
  %l2 = insertelement <8 x i64> %l1, i64 %plain, i32 2
  %l3 = insertelement <8 x i64> %l2, i64 %plain, i32 3
  %l4 = insertelement <8 x i64> %l3, i64 %plain, i32 4
  %l5 = insertelement <8 x i64> %l4, i64 %plain, i32 5
  %l6 = insertelement <8 x i64> %l5, i64 %plain, i32 6
  %u = insertelement <8 x i64> %l6, i64 %plain, i32 7
  %s = add <8 x i64> %u, <i64 0, i64 1, i64 2, i64 3, i64 4, i64 5, i64 6, i64 7>
  %o = ashr <8 x i64> %s, splat (i64 3)
  %v = call <8 x i32> @__pseudo_gather_base_offsets64_i32(ptr %b, i32 4, <8 x i64> %o, <8 x i32> <i32 0, i32 -1, i32 -1, i32 0, i32 0, i32 0, i32 0, i32 0>)
  ret <8 x i32> %v
}

; Lanes that are all multiples of 8 still make the offsets the same in all
; lanes: the gather becomes a load and a broadcast.
; CHECK-LABEL: define <8 x i32> @aligned_lanes(
; CHECK-NOT: @__pseudo_gather
; CHECK: load i32
; CHECK: ret <8 x i32>
define <8 x i32> @aligned_lanes(ptr %b, i64 %x) {
  %flagged = shl nuw i64 %x, 3
  %plain = shl i64 %x, 3
  %l0 = insertelement <8 x i64> poison, i64 %flagged, i32 0
  %l1 = insertelement <8 x i64> %l0, i64 %plain, i32 1
  %l2 = insertelement <8 x i64> %l1, i64 %plain, i32 2
  %l3 = insertelement <8 x i64> %l2, i64 %plain, i32 3
  %l4 = insertelement <8 x i64> %l3, i64 %plain, i32 4
  %l5 = insertelement <8 x i64> %l4, i64 %plain, i32 5
  %l6 = insertelement <8 x i64> %l5, i64 %plain, i32 6
  %u = insertelement <8 x i64> %l6, i64 %plain, i32 7
  %s = add <8 x i64> %u, <i64 0, i64 1, i64 2, i64 3, i64 4, i64 5, i64 6, i64 7>
  %o = ashr <8 x i64> %s, splat (i64 3)
  %v = call <8 x i32> @__pseudo_gather_base_offsets64_i32(ptr %b, i32 4, <8 x i64> %o, <8 x i32> <i32 0, i32 -1, i32 -1, i32 0, i32 0, i32 0, i32 0, i32 0>)
  ret <8 x i32> %v
}
