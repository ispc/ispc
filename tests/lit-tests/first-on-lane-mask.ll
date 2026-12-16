; The pointer of a masked load that can't come from lane 0 comes from the
; first lane that is on. A lane is on if its sign bit is set, as the hardware
; gathers test it: for the mask <0, 1, -1, ...> it is lane 2, not lane 1. If
; no lane is on, cttz gives the number of lanes, which is taken to lane 0. With
; a power of two lanes that is a mask by nElts - 1; with 6 lanes it is a
; select, as the mask by 5 would take lane 3 to lane 1.
;
; RUN: %{ispc-opt} --target=avx2-i32x8 --passes=improve-memory-ops %s -o - | FileCheck %s
; REQUIRES: X86_ENABLED

declare <6 x i32> @__pseudo_gather_base_offsets32_i32(ptr, i32, <6 x i32>, <6 x i32>)
declare <6 x i32> @__masked_load_i32(ptr, <6 x i32>)

; For s = INT_MIN, lane 0 of s + <-1, 0, ...> overflows, so the pointer comes
; from the first lane that is on.
; CHECK-LABEL: define <6 x i32> @six_lanes(
; CHECK: %on = icmp slt <6 x i32> %mask, zeroinitializer
; CHECK: %on_bits = bitcast <6 x i1> %on to i6
; CHECK: %first_on = call i6 @llvm.cttz.i6(i6 %on_bits, i1 false)
; CHECK: %none_on = icmp eq i6 %first_on, 6
; CHECK: %first_on_lane = select i1 %none_on, i6 0, i6 %first_on
; CHECK: %first_on_lane_cast = zext i6 %first_on_lane to i64
; CHECK: call <6 x i32> @__masked_load_i32
; CHECK: ret <6 x i32>
define <6 x i32> @six_lanes(ptr %b, i32 %s, <6 x i32> %mask) {
  %i = insertelement <6 x i32> poison, i32 %s, i64 0
  %u = shufflevector <6 x i32> %i, <6 x i32> poison, <6 x i32> zeroinitializer
  %x = add nsw <6 x i32> %u, <i32 -1, i32 0, i32 1, i32 2, i32 3, i32 4>
  %v = call <6 x i32> @__pseudo_gather_base_offsets32_i32(ptr %b, i32 4, <6 x i32> %x, <6 x i32> %mask)
  ret <6 x i32> %v
}
