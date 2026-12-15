; Splitting the constant off (x + 1) << 1 gives x << 1, which may wrap where
; the source shift doesn't: for x = -2^62 - 1, (x + 1) << 1 is INT64_MIN, but
; x << 1 overflows. The new shift is not nsw.
;
; RUN: %{ispc-opt} --target=sse4-i32x4 --addressing=64 --passes=improve-memory-ops %s -o - | FileCheck %s
; REQUIRES: X86_ENABLED

declare <4 x i32> @__pseudo_gather_factored_base_offsets64_i32(ptr, <4 x i64>, i32, <4 x i64>, <4 x i32>)

; CHECK-LABEL: define <4 x i32> @shift_of_sum(
; CHECK-NOT: shl nsw <4 x i64> %x,
; CHECK: shl <4 x i64> %x, splat (i64 1)
; CHECK-NOT: shl nsw <4 x i64> %x,
; CHECK: ret <4 x i32>
define <4 x i32> @shift_of_sum(ptr %p, <4 x i64> %x, ptr %out) {
  %u = add nsw <4 x i64> %x, splat (i64 1)
  store <4 x i64> %u, ptr %out
  %s = shl nsw <4 x i64> %u, splat (i64 1)
  %r = call <4 x i32> @__pseudo_gather_factored_base_offsets64_i32(ptr %p, <4 x i64> %s, i32 4, <4 x i64> zeroinitializer, <4 x i32> splat (i32 -1))
  ret <4 x i32> %r
}
