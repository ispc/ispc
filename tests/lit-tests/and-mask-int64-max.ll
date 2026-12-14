; An and with the mask INT64_MAX keeps the low 63 bits of the lanes. The
; linearity check of the lanes divides them by the mask plus one, 2^63, which
; doesn't fit a signed 64-bit divisor: the check gives up, and the gather keeps
; its offsets.
;
; RUN: %{ispc-opt} --target=sse4-i32x4 --addressing=64 --passes=improve-memory-ops %s -o - | FileCheck %s
; REQUIRES: X86_ENABLED

declare <4 x i8> @__pseudo_gather_i8(<4 x ptr>, <4 x i32>)
declare <4 x i8> @__pseudo_gather_factored_base_offsets64_i8(ptr, <4 x i64>, i32, <4 x i64>, <4 x i32>)

; CHECK-LABEL: define <4 x i8> @mask_int64_max(
; CHECK: call <4 x i8> @__pseudo_gather_factored_base_offsets64_i8(ptr %b, <4 x i64> %m, i32 1,
define <4 x i8> @mask_int64_max(ptr %p, ptr %q, i1 %c, i64 %x) {
  %xv = insertelement <4 x i64> poison, i64 %x, i64 0
  %xs = shufflevector <4 x i64> %xv, <4 x i64> poison, <4 x i32> zeroinitializer
  %i = add nsw <4 x i64> %xs, <i64 0, i64 1, i64 2, i64 3>
  %m = and <4 x i64> %i, splat (i64 9223372036854775807)
  %b = select i1 %c, ptr %p, ptr %q
  %a = getelementptr i8, ptr %b, <4 x i64> %m
  %r = call <4 x i8> @__pseudo_gather_i8(<4 x ptr> %a, <4 x i32> splat (i32 -1))
  ret <4 x i8> %r
}
