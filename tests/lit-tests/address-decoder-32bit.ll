; The decoder with 32-bit pointers (the data layout of the 32-bit x86
; targets). Offsets are computed modulo 2^32, as the GEPs compute them: the
; constant offset of a struct field at 2^32 is 0, so the root is at the start
; of @big (a valid 4-byte object; only the GEP's source type is that large), and a stride of 2^32 bytes adds 0 for every index (no term).
; The planner sign extends an index narrower than 32 bits to the 32-bit
; offsets, and InstructionSimplify leaves a comparison alone whose GEP has a
; type that is larger than 32-bit offsets can count, also where only a type
; nested in its source type is that large.
;
; RUN: %{ispc-opt} --target=avx2-i32x4 --passes=print-memory-access %s -o /dev/null 2>&1 | FileCheck %s
; RUN: %{ispc-opt} --target=avx2-i32x4 --passes=improve-memory-ops %s -o - | FileCheck %s --check-prefix=PLAN
; RUN: %{ispc-opt} --target=avx2-i32x4 --passes=instruction-simplify %s -o - | FileCheck %s --check-prefix=SIMPLIFY
; REQUIRES: X86_ENABLED

target datalayout = "e-m:e-p:32:32-p270:32:32-p271:32:32-p272:64:64-i128:128-f64:32:64-f80:32-n8:16:32-S128"

%Big = type { [4294967296 x i8], i32 }
%BigArray = type { [4294967296 x i8], [8 x i32] }

@big = global i32 0

declare <4 x float> @__pseudo_gather_float(<4 x ptr>, <4 x i32>)
declare <4 x i32> @__pseudo_gather_i32(<4 x ptr>, <4 x i32>)
declare <4 x i32> @__pseudo_gather_base_offsets32_i32(ptr, i32, <4 x i32>, <4 x i32>)

; CHECK-LABEL: memory accesses of @big_field:
; CHECK:      address: uniform base ptr getelementptr (%Big, ptr @big, i32 0, i32 1) (scalar, gep), based on root, object of 4 bytes{{$}}
; CHECK-NEXT:   term: <4 x i32> %i * 1
define <4 x float> @big_field(<4 x i32> %i, <4 x i32> %m) {
  %p = getelementptr i8, ptr getelementptr (%Big, ptr @big, i32 0, i32 1), <4 x i32> %i
  %v = call <4 x float> @__pseudo_gather_float(<4 x ptr> %p, <4 x i32> %m)
  ret <4 x float> %v
}

; CHECK-LABEL: memory accesses of @wide_stride:
; CHECK:      address: uniform base ptr %r (scalar, gep), based on root{{$}}
; CHECK-NOT:    term:
; CHECK:        lanes: 0 0 0 0 (i32)
define <4 x float> @wide_stride(ptr %r, <4 x i32> %i, <4 x i32> %m) {
  %p = getelementptr [4294967296 x i8], ptr %r, <4 x i32> %i
  %v = call <4 x float> @__pseudo_gather_float(<4 x ptr> %p, <4 x i32> %m)
  ret <4 x float> %v
}

; PLAN-LABEL: define <4 x i32> @narrow_index(
; PLAN: [[I:%.*]] = sext <4 x i8> %i to <4 x i32>
; PLAN: call <4 x i32> @__pseudo_gather_base_offsets32_i32(ptr %p, i32 4, <4 x i32> [[I]], <4 x i32> %m)
define <4 x i32> @narrow_index(ptr %p, <4 x i8> %i, <4 x i32> %m) {
  %g = getelementptr i32, ptr %p, <4 x i8> %i
  %v = call <4 x i32> @__pseudo_gather_i32(<4 x ptr> %g, <4 x i32> %m)
  ret <4 x i32> %v
}

; SIMPLIFY-LABEL: define <4 x i1> @big_compare(
; SIMPLIFY: icmp eq <4 x ptr> %g, %s
define <4 x i1> @big_compare(ptr %p, <4 x i32> %i) {
  %v = insertelement <4 x ptr> poison, ptr %p, i32 0
  %s = shufflevector <4 x ptr> %v, <4 x ptr> poison, <4 x i32> zeroinitializer
  %g = getelementptr %BigArray, ptr %p, i32 0, i32 1, <4 x i32> %i
  %eq = icmp eq <4 x ptr> %g, %s
  ret <4 x i1> %eq
}

; SIMPLIFY-LABEL: define <4 x i1> @big_nested_compare(
; SIMPLIFY: icmp eq <4 x ptr> %g, %s
define <4 x i1> @big_nested_compare(ptr %p, <4 x i32> %i) {
  %v = insertelement <4 x ptr> poison, ptr %p, i32 0
  %s = shufflevector <4 x ptr> %v, <4 x ptr> poison, <4 x i32> zeroinitializer
  %g = getelementptr [0 x %Big], ptr %p, <4 x i32> %i, i32 0, i32 1
  %eq = icmp eq <4 x ptr> %g, %s
  ret <4 x i1> %eq
}
