; As ispc does, ispc-opt targets the web for WebAssembly, wasm-i32x4 without
; --arch selects wasm32, and wasm32 without --target selects wasm-i32x4. A
; module without a triple and a data layout then gets the 32-bit layout of
; wasm32, and LowerVaryingGEPs lowers a varying GEP to the arithmetic of 32-bit
; addresses.
;
; RUN: %{ispc-opt} --target=wasm-i32x4 --passes=lower-varying-geps %s -o - | FileCheck %s
; RUN: %{ispc-opt} --target=wasm-i32x4 --arch=wasm32 --passes=lower-varying-geps %s -o - | FileCheck %s
; RUN: %{ispc-opt} --arch=wasm32 --passes=lower-varying-geps %s -o - | FileCheck %s
; REQUIRES: WASM_ENABLED

; CHECK: target datalayout = "e-m:e-p:32:32
; CHECK-LABEL: define <4 x i32> @varying_offsets(
; CHECK-NEXT: [[B:%.*]] = ptrtoint ptr %a to i32
; CHECK-NEXT: [[I:%.*]] = insertelement <4 x i32> poison, i32 [[B]], i32 0
; CHECK-NEXT: [[S:%.*]] = shufflevector <4 x i32> [[I]], <4 x i32> poison, <4 x i32> zeroinitializer
; CHECK-NEXT: %p = add <4 x i32> [[S]], %o
; CHECK-NEXT: ret <4 x i32> %p
define <4 x i32> @varying_offsets(ptr %a, <4 x i32> %o) {
  %p = getelementptr i8, ptr %a, <4 x i32> %o
  %r = ptrtoint <4 x ptr> %p to <4 x i32>
  ret <4 x i32> %r
}
