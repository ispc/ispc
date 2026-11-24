; A vector of pointers bitcast from a value of the byte type b256 can hold a
; different pointer in every lane: the decoder takes it as per-lane, not as a
; uniform base. (The byte type exists from LLVM 23.)
;
; RUN: %{ispc-opt} --target=avx2-i32x4 --passes=print-memory-access %s -o /dev/null 2>&1 | FileCheck %s
; REQUIRES: X86_ENABLED && LLVM_23_0+

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"

declare <4 x float> @__pseudo_gather64_float(<4 x i64>, <4 x i32>)

; CHECK-LABEL: memory accesses of @from_bytes:
; CHECK:      address: per-lane base <4 x ptr> %p (other)
; CHECK-NEXT:   lanes: 0 0 0 0 (i64)
define <4 x float> @from_bytes(b256 %raw, <4 x i32> %m) {
  %p = bitcast b256 %raw to <4 x ptr>
  %a = ptrtoint <4 x ptr> %p to <4 x i64>
  %v = call <4 x float> @__pseudo_gather64_float(<4 x i64> %a, <4 x i32> %m)
  ret <4 x float> %v
}
