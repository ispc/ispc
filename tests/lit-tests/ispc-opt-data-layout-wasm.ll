; As ispc does, ispc-opt targets the web for WebAssembly, wasm-i32x4 without
; --arch selects wasm32, and wasm32 without --target selects wasm-i32x4. A
; module without a triple and a data layout then gets the 32-bit layout of
; wasm32, in which a GEP of 2^32 bytes from p is p, so InstructionSimplify
; folds its comparison with the splat of p to true.
;
; RUN: %{ispc-opt} --target=wasm-i32x4 --passes=instruction-simplify %s -o - | FileCheck %s
; RUN: %{ispc-opt} --target=wasm-i32x4 --arch=wasm32 --passes=instruction-simplify %s -o - | FileCheck %s
; RUN: %{ispc-opt} --arch=wasm32 --passes=instruction-simplify %s -o - | FileCheck %s
; REQUIRES: WASM_ENABLED

; CHECK: target datalayout = "e-m:e-p:32:32
; CHECK-LABEL: define <4 x i1> @wrap(
; CHECK: ret <4 x i1> splat (i1 true)
define <4 x i1> @wrap(ptr %p) {
  %g = getelementptr i8, ptr %p, <4 x i64> splat (i64 4294967296)
  %pi = insertelement <4 x ptr> poison, ptr %p, i64 0
  %ps = shufflevector <4 x ptr> %pi, <4 x ptr> poison, <4 x i32> zeroinitializer
  %c = icmp eq <4 x ptr> %g, %ps
  ret <4 x i1> %c
}
