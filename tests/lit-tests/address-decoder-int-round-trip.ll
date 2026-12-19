; Xe casts the pointers of a gather or scatter to the address space of the
; pseudo op through their integers. Where the integer, the pointers of both
; spaces and their offsets have one width, the decoder reads the GEP under the
; integers, so the access is planned as the same access without the casts: a
; vector load for contiguous lanes, a based gather otherwise. Where a width
; differs (the 32-bit pointers of address space 270), it stops at the
; inttoptr. Off Xe it also stops where the cast between the spaces isn't a
; no-op: the base of the plan is cast to the space of the gather, and an x86
; FS-relative pointer (address space 257) addresses other memory than a flat
; pointer with the same bits.
;
; RUN: %{ispc-opt} --target=avx2-i32x4 --passes=print-memory-access %s -o /dev/null 2>&1 | FileCheck %s
; RUN: %{ispc-opt} --target=avx2-i32x4 --passes=improve-memory-ops %s -o - | FileCheck %s --check-prefix=PLAN
; REQUIRES: X86_ENABLED

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"

declare <4 x i32> @__pseudo_gather_i32(<4 x ptr>, <4 x i32>)
declare <4 x i32> @__pseudo_gather_base_offsets64_i32(ptr, i32, <4 x i64>, <4 x i32>)
declare <4 x i32> @__pseudo_gather_base_offsets32_i32(ptr, i32, <4 x i32>, <4 x i32>)
declare <4 x i32> @__masked_load_i32(ptr, <4 x i32>)

; CHECK-LABEL: memory accesses of @contiguous:
; CHECK:      address: uniform base ptr addrspace(1) %p
; PLAN-LABEL: define <4 x i32> @contiguous(
; PLAN:       load <4 x i32>, ptr %{{.*}}, align 4
; PLAN-NOT:   @__pseudo_gather
; PLAN:       ret <4 x i32>
define <4 x i32> @contiguous(ptr addrspace(1) %p) {
  %g = getelementptr i32, ptr addrspace(1) %p, <4 x i64> <i64 0, i64 1, i64 2, i64 3>
  %i = ptrtoint <4 x ptr addrspace(1)> %g to <4 x i64>
  %q = inttoptr <4 x i64> %i to <4 x ptr>
  %r = call <4 x i32> @__pseudo_gather_i32(<4 x ptr> %q, <4 x i32> splat (i32 -1))
  ret <4 x i32> %r
}

; CHECK-LABEL: memory accesses of @varying:
; CHECK:      address: uniform base ptr addrspace(1) %p
; CHECK-NEXT:   term: <4 x i64> %k * 4
; PLAN-LABEL: define <4 x i32> @varying(
; PLAN:       call <4 x i32> @__pseudo_gather_base_offsets64_i32(ptr %{{.*}}, i32 4, <4 x i64> %k,
define <4 x i32> @varying(ptr addrspace(1) %p, <4 x i64> %k) {
  %g = getelementptr i32, ptr addrspace(1) %p, <4 x i64> %k
  %i = ptrtoint <4 x ptr addrspace(1)> %g to <4 x i64>
  %q = inttoptr <4 x i64> %i to <4 x ptr>
  %r = call <4 x i32> @__pseudo_gather_i32(<4 x ptr> %q, <4 x i32> splat (i32 -1))
  ret <4 x i32> %r
}

; CHECK-LABEL: memory accesses of @narrow_space:
; CHECK:      address: integer base <4 x ptr> %q (inttoptr)
; PLAN-LABEL: define <4 x i32> @narrow_space(
; PLAN:       call <4 x i32> @__pseudo_gather_i32(<4 x ptr> %q,
define <4 x i32> @narrow_space(ptr addrspace(270) %p) {
  %g = getelementptr i32, ptr addrspace(270) %p, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  %i = ptrtoint <4 x ptr addrspace(270)> %g to <4 x i64>
  %q = inttoptr <4 x i64> %i to <4 x ptr>
  %r = call <4 x i32> @__pseudo_gather_i32(<4 x ptr> %q, <4 x i32> splat (i32 -1))
  ret <4 x i32> %r
}

; CHECK-LABEL: memory accesses of @fs_space:
; CHECK:      address: integer base <4 x ptr> %q (inttoptr)
; PLAN-LABEL: define <4 x i32> @fs_space(
; PLAN:       call <4 x i32> @__pseudo_gather_i32(<4 x ptr> %q,
define <4 x i32> @fs_space(ptr addrspace(257) %p) {
  %g = getelementptr i32, ptr addrspace(257) %p, <4 x i64> <i64 0, i64 1, i64 2, i64 3>
  %i = ptrtoint <4 x ptr addrspace(257)> %g to <4 x i64>
  %q = inttoptr <4 x i64> %i to <4 x ptr>
  %r = call <4 x i32> @__pseudo_gather_i32(<4 x ptr> %q, <4 x i32> splat (i32 -1))
  ret <4 x i32> %r
}
