; The constant split off the offset s + ((s + 3) << y), with s = (x + 1) * 3, is
; the constant part of s, which s + 3 also splits off and adds 3 to. The parts
; that the result doesn't use, like that sum, are deleted after the split, but
; not the constant part of s, which the gather built from the result hasn't
; used yet. A split that the plan rejects leaves the function as it was.
;
; RUN: %{ispc-opt} --target=sse4-i32x4 --addressing=64 --passes=improve-memory-ops %s -o - | FileCheck %s
; REQUIRES: X86_ENABLED

declare <4 x i8> @__pseudo_gather_factored_base_offsets32_i8(ptr, <4 x i32>, i32, <4 x i32>, <4 x i32>)
declare <4 x i8> @__pseudo_gather_factored_base_offsets64_i8(ptr, <4 x i64>, i32, <4 x i64>, <4 x i32>)
declare <4 x i8> @__pseudo_gather_base_offsets32_i8(ptr, i32, <4 x i32>, <4 x i32>)
declare <4 x i8> @__pseudo_gather_base_offsets64_i8(ptr, i32, <4 x i64>, <4 x i32>)

; CHECK-LABEL: define <4 x i8> @shared_result(
; CHECK-NOT: badref
; CHECK: %[[C:.*]] = mul <4 x i64> splat (i64 1), splat (i64 3)
; CHECK-NOT: badref
; CHECK: %[[D:.*]] = mul <4 x i64> %[[C]], splat (i64 1)
; CHECK: %[[E:.*]] = add <4 x i64> %[[D]], zeroinitializer
; CHECK-NOT: badref
; CHECK: call <4 x i8> @__pseudo_gather_factored_base_offsets64_i8(ptr %a, <4 x i64> %{{.*}}, i32 1, <4 x i64> %[[E]],
define <4 x i8> @shared_result(ptr %a, <4 x i64> %x, <4 x i64> %y) {
  %b = add nsw <4 x i64> %x, splat (i64 1)
  %s = mul nsw <4 x i64> %b, splat (i64 3)
  %s3 = add nuw nsw <4 x i64> %s, splat (i64 3)
  %t = shl <4 x i64> %s3, %y
  %i = add nsw <4 x i64> %t, %s
  %v = call <4 x i8> @__pseudo_gather_factored_base_offsets64_i8(ptr %a, <4 x i64> %i, i32 1, <4 x i64> zeroinitializer, <4 x i32> splat (i32 -1))
  ret <4 x i8> %v
}

; CHECK-LABEL: define <4 x i8> @no_plan(
; CHECK-NEXT: %s = add <4 x i64> %x, splat (i64 1)
; CHECK-NEXT: %p = mul <4 x i64> %s, %s
; CHECK-NEXT: %offset = shl <4 x i64> %p, %y
; CHECK-NEXT: %v = call <4 x i8> @__pseudo_gather_factored_base_offsets64_i8(ptr %b, <4 x i64> %offset, i32 1, <4 x i64> zeroinitializer, <4 x i32> %m)
; CHECK-NEXT: ret <4 x i8> %v
define <4 x i8> @no_plan(ptr %b, <4 x i64> %x, <4 x i64> %y, <4 x i32> %m) {
  %s = add <4 x i64> %x, splat (i64 1)
  %p = mul <4 x i64> %s, %s
  %offset = shl <4 x i64> %p, %y
  %v = call <4 x i8> @__pseudo_gather_factored_base_offsets64_i8(ptr %b, <4 x i64> %offset, i32 1, <4 x i64> zeroinitializer, <4 x i32> %m)
  ret <4 x i8> %v
}
