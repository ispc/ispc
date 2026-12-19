; A base recovered from a loaded integer is not taken when the offsets may
; carry a pointer, also in a lane of a constant vector: lane 0 here is
; ptrtoint(@a), and a base of %n would give the load %n's provenance, not
; @a's. The gather is left as it is.
;
; RUN: %{ispc-opt} --target=sse4-i32x4 --addressing=64 --passes=improve-memory-ops %s -o - | FileCheck %s
; REQUIRES: X86_ENABLED

@a = global i32 1

declare <4 x i32> @__pseudo_gather_i32(<4 x ptr>, <4 x i32>)
declare <4 x i32> @__pseudo_gather_factored_base_offsets64_i32(ptr, <4 x i64>, i32, <4 x i64>, <4 x i32>)

; CHECK-LABEL: define <4 x i32> @global_in_lane(
; CHECK-NOT: inttoptr i64 %n
; CHECK: call <4 x i32> @__pseudo_gather_i32(<4 x ptr> %p,
define <4 x i32> @global_in_lane(ptr %slot) {
  %n = load i64, ptr %slot
  %i = insertelement <4 x i64> poison, i64 %n, i32 0
  %s = shufflevector <4 x i64> %i, <4 x i64> poison, <4 x i32> zeroinitializer
  %v = add <4 x i64> %s, <i64 ptrtoint (ptr @a to i64), i64 0, i64 0, i64 0>
  %p = inttoptr <4 x i64> %v to <4 x ptr>
  %r = call <4 x i32> @__pseudo_gather_i32(<4 x ptr> %p, <4 x i32> <i32 -1, i32 0, i32 0, i32 0>)
  ret <4 x i32> %r
}
