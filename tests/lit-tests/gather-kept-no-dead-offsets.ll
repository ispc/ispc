; A gather that stays leaves no instructions behind: the offsets that the
; planner computes at the width of the pointer to check its lanes are removed
; again, and a second run changes nothing.
;
; RUN: %{ispc-opt} --target=avx2-i32x8 --passes=improve-memory-ops %s -o - | %{ispc-opt} --target=avx2-i32x8 --passes=improve-memory-ops - -o - | FileCheck %s
; REQUIRES: X86_ENABLED

declare <8 x i32> @__pseudo_gather_base_offsets32_i32(ptr, i32, <8 x i32>, <8 x i32>)
declare <8 x i32> @__pseudo_gather_factored_base_offsets32_i32(ptr, <8 x i32>, i32, <8 x i32>, <8 x i32>)

; CHECK-LABEL: define <8 x i32> @keep(
; CHECK-NEXT: %val = call <8 x i32> @__pseudo_gather_base_offsets32_i32(ptr %p, i32 1, <8 x i32> %idx, <8 x i32> %mask)
; CHECK-NEXT: ret <8 x i32> %val
define <8 x i32> @keep(ptr %p, <8 x i32> %idx, <8 x i32> %mask) {
  %val = call <8 x i32> @__pseudo_gather_base_offsets32_i32(ptr %p, i32 1, <8 x i32> %idx, <8 x i32> %mask)
  ret <8 x i32> %val
}

; CHECK-LABEL: define <8 x i32> @keep_factored(
; CHECK-NEXT: %val = call <8 x i32> @__pseudo_gather_factored_base_offsets32_i32(ptr %p, <8 x i32> %idx, i32 4, <8 x i32> %delta, <8 x i32> %mask)
; CHECK-NEXT: ret <8 x i32> %val
define <8 x i32> @keep_factored(ptr %p, <8 x i32> %idx, <8 x i32> %delta, <8 x i32> %mask) {
  %val = call <8 x i32> @__pseudo_gather_factored_base_offsets32_i32(ptr %p, <8 x i32> %idx, i32 4, <8 x i32> %delta, <8 x i32> %mask)
  ret <8 x i32> %val
}
