; Moving the constants out of (x + c1) + c2 regroups them as x + (c1 + c2).
; With nsw on both adds, the sign extended offset is sext(x) + sext(c1 + c2)
; only if c1 + c2 doesn't overflow either. For x = INT32_MIN, (x + INT32_MAX)
; + 1 is 0, but INT32_MAX + 1 wraps to INT32_MIN, which would move the address
; by -2^32. Such constants stay in the offsets.
;
; RUN: %{ispc-opt} --target=sse4-i32x4 --passes=improve-memory-ops %s -o - | FileCheck %s
; REQUIRES: X86_ENABLED

declare <4 x i8> @__pseudo_gather_factored_base_offsets32_i8(ptr, <4 x i32>, i32, <4 x i32>, <4 x i32>)
declare <4 x i8> @__pseudo_gather_factored_base_offsets64_i8(ptr, <4 x i64>, i32, <4 x i64>, <4 x i32>)
declare <4 x i8> @__pseudo_gather_i8(<4 x ptr>, <4 x i32>)
declare <4 x i8> @__masked_load_i8(ptr, <4 x i32>)

; CHECK-LABEL: define <4 x i8> @regrouped_overflow(
; CHECK: %o = add nsw <4 x i32> %a, splat (i32 1)
; CHECK: call <4 x i8> @__pseudo_gather_factored_base_offsets32_i8(ptr %base, <4 x i32> %o, i32 1, <4 x i32> zeroinitializer, <4 x i32> %mask)
; CHECK: ret
define <4 x i8> @regrouped_overflow(ptr %base, <4 x i32> %x, <4 x i32> %mask) {
  %a = add nsw <4 x i32> %x, splat (i32 2147483647)
  %o = add nsw <4 x i32> %a, splat (i32 1)
  %v = call <4 x i8> @__pseudo_gather_factored_base_offsets32_i8(ptr %base, <4 x i32> %o, i32 1, <4 x i32> zeroinitializer, <4 x i32> %mask)
  ret <4 x i8> %v
}

; 1 + 2 doesn't overflow: the constants move to the delta.
; CHECK-LABEL: define <4 x i8> @regrouped(
; CHECK: call <4 x i8> @__pseudo_gather_factored_base_offsets32_i8(ptr %base, <4 x i32> %x, i32 1, <4 x i32> {{%.*}}, <4 x i32> %mask)
; CHECK: ret
define <4 x i8> @regrouped(ptr %base, <4 x i32> %x, <4 x i32> %mask) {
  %a = add nsw <4 x i32> %x, splat (i32 1)
  %o = add nsw <4 x i32> %a, splat (i32 2)
  %v = call <4 x i8> @__pseudo_gather_factored_base_offsets32_i8(ptr %base, <4 x i32> %o, i32 1, <4 x i32> zeroinitializer, <4 x i32> %mask)
  ret <4 x i8> %v
}

; The same under a sext, in a GEP of a GEP of lane offsets, as the frontend
; emits (p + programIndex)[(x + INT32_MAX) + 1] at -O0: the sum stays in the
; offsets, and the delta is 0.
; CHECK-LABEL: define <4 x i8> @nested_regrouped_overflow(
; CHECK: [[T:%.*]] = add <4 x i64> %te, %oe
; CHECK: call <4 x i8> @__pseudo_gather_factored_base_offsets64_i8(ptr %p, <4 x i64> [[T]], i32 1, <4 x i64> zeroinitializer, <4 x i32> %mask)
; CHECK: ret
define <4 x i8> @nested_regrouped_overflow(ptr %p, <4 x i32> %x, <4 x i32> %mask) {
  %a = add nsw <4 x i32> %x, splat (i32 2147483647)
  %o = add nsw <4 x i32> %a, splat (i32 1)
  %i = insertelement <4 x ptr> poison, ptr %p, i32 0
  %b = shufflevector <4 x ptr> %i, <4 x ptr> poison, <4 x i32> zeroinitializer
  %t = trunc <4 x i64> <i64 0, i64 1, i64 2, i64 3> to <4 x i32>
  %te = sext <4 x i32> %t to <4 x i64>
  %g1 = getelementptr i8, <4 x ptr> %b, <4 x i64> %te
  %oe = sext <4 x i32> %o to <4 x i64>
  %g2 = getelementptr i8, <4 x ptr> %g1, <4 x i64> %oe
  %v = call <4 x i8> @__pseudo_gather_i8(<4 x ptr> %g2, <4 x i32> %mask)
  ret <4 x i8> %v
}
