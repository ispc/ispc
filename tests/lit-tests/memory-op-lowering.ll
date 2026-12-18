; Each pseudo gather, scatter, prefetch and masked store is lowered to the
; target builtin of the same kind, form, element and offset width; a masked
; store to a vector-typed alloca uses the blend variant. The general forms
; take a vector of pointers, which is converted to integers of the pointer
; width (64 bits for a prefetch).
;
; RUN: %{ispc-opt} --target=avx2-i32x8 --passes=replace-pseudo-memory-ops %s -o - | FileCheck %s
; REQUIRES: X86_ENABLED

declare <8 x i32> @__pseudo_gather_i32(<8 x ptr>, <8 x i32>)
declare <8 x float> @__pseudo_gather_float(<8 x ptr>, <8 x i32>)
declare <8 x i16> @__pseudo_gather_base_offsets32_i16(ptr, i32, <8 x i32>, <8 x i32>)
declare void @__pseudo_scatter_i8(<8 x ptr>, <8 x i8>, <8 x i32>)
declare void @__pseudo_scatter_base_offsets64_half(ptr, i32, <8 x i64>, <8 x half>, <8 x i32>)
declare void @__pseudo_scatter_factored_base_offsets32_i64(ptr, <8 x i32>, i32, <8 x i32>, <8 x i64>, <8 x i32>)
declare void @__pseudo_prefetch_read_varying_nt(<8 x ptr>, <8 x i32>)
declare void @__pseudo_prefetch_write_varying_3(<8 x ptr>, <8 x i32>)
declare void @__pseudo_masked_store_float(ptr, <8 x float>, <8 x i32>)

declare <8 x i32> @__gather64_i32(<8 x i64>, <8 x i32>)
declare <8 x float> @__gather64_float(<8 x i64>, <8 x i32>)
declare <8 x i32> @__gather64_generic_i32(<8 x i64>, <8 x i32>)
declare <8 x float> @__gather64_generic_float(<8 x i64>, <8 x i32>)
; Defined: a base+offsets or factored gather whose builtin is only declared
; is loaded lane by lane instead (gather-emulated-generic.ll).
define <8 x i16> @__gather_base_offsets32_i16(ptr %p, i32 %scale, <8 x i32> %offsets, <8 x i32> %mask) {
  ret <8 x i16> zeroinitializer
}
declare void @__scatter64_i8(<8 x i64>, <8 x i8>, <8 x i32>)
declare void @__scatter64_generic_i8(<8 x i64>, <8 x i8>, <8 x i32>)
declare void @__scatter_base_offsets64_half(ptr, i32, <8 x i64>, <8 x half>, <8 x i32>)
declare void @__scatter_factored_base_offsets32_i64(ptr, <8 x i32>, i32, <8 x i32>, <8 x i64>, <8 x i32>)
declare void @__prefetch_read_varying_nt(<8 x i64>, <8 x i32>)
declare void @__prefetch_write_varying_3(<8 x i64>, <8 x i32>)
declare void @__masked_store_float(ptr, <8 x float>, <8 x i32>)
declare void @__masked_store_blend_float(ptr, <8 x float>, <8 x i32>)

; CHECK-LABEL: define void @lower_all(
; CHECK: [[I1:%.*]] = ptrtoint <8 x ptr> %ptrs to <8 x i64>
; CHECK: call <8 x i32> @__gather64_i32(<8 x i64> [[I1]], <8 x i32> %m)
; CHECK: [[I2:%.*]] = ptrtoint <8 x ptr> %ptrs to <8 x i64>
; CHECK: call <8 x float> @__gather64_float(<8 x i64> [[I2]], <8 x i32> %m)
; CHECK: call <8 x i16> @__gather_base_offsets32_i16(ptr %p, i32 2, <8 x i32> %a32, <8 x i32> %m)
; CHECK: [[I3:%.*]] = ptrtoint <8 x ptr> %ptrs to <8 x i64>
; CHECK: call void @__scatter64_i8(<8 x i64> [[I3]], <8 x i8> %v8, <8 x i32> %m)
; CHECK: call void @__scatter_base_offsets64_half(ptr %p, i32 2, <8 x i64> %a64, <8 x half> %vh, <8 x i32> %m)
; CHECK: call void @__scatter_factored_base_offsets32_i64(ptr %p, <8 x i32> %a32, i32 8, <8 x i32> zeroinitializer, <8 x i64> %v64, <8 x i32> %m)
; CHECK: [[I4:%.*]] = ptrtoint <8 x ptr> %ptrs to <8 x i64>
; CHECK: call void @__prefetch_read_varying_nt(<8 x i64> [[I4]], <8 x i32> %m)
; CHECK: [[I5:%.*]] = ptrtoint <8 x ptr> %ptrs to <8 x i64>
; CHECK: call void @__prefetch_write_varying_3(<8 x i64> [[I5]], <8 x i32> %m)
; CHECK: call void @__masked_store_float(ptr %p, <8 x float> %vf, <8 x i32> %m)
; CHECK: call void @__masked_store_blend_float(ptr %local, <8 x float> %vf, <8 x i32> %m)
; CHECK-NOT: @__pseudo_
; CHECK: ret void
define void @lower_all(ptr %p, <8 x ptr> %ptrs, <8 x i32> %a32, <8 x i64> %a64, <8 x i8> %v8, <8 x half> %vh,
                       <8 x i64> %v64, <8 x float> %vf, <8 x i32> %m) {
  %local = alloca <8 x float>
  %g1 = call <8 x i32> @__pseudo_gather_i32(<8 x ptr> %ptrs, <8 x i32> %m)
  %g2 = call <8 x float> @__pseudo_gather_float(<8 x ptr> %ptrs, <8 x i32> %m)
  %g3 = call <8 x i16> @__pseudo_gather_base_offsets32_i16(ptr %p, i32 2, <8 x i32> %a32, <8 x i32> %m)
  call void @__pseudo_scatter_i8(<8 x ptr> %ptrs, <8 x i8> %v8, <8 x i32> %m)
  call void @__pseudo_scatter_base_offsets64_half(ptr %p, i32 2, <8 x i64> %a64, <8 x half> %vh, <8 x i32> %m)
  call void @__pseudo_scatter_factored_base_offsets32_i64(ptr %p, <8 x i32> %a32, i32 8, <8 x i32> zeroinitializer, <8 x i64> %v64, <8 x i32> %m)
  call void @__pseudo_prefetch_read_varying_nt(<8 x ptr> %ptrs, <8 x i32> %m)
  call void @__pseudo_prefetch_write_varying_3(<8 x ptr> %ptrs, <8 x i32> %m)
  call void @__pseudo_masked_store_float(ptr %p, <8 x float> %vf, <8 x i32> %m)
  call void @__pseudo_masked_store_float(ptr %local, <8 x float> %vf, <8 x i32> %m)
  ret void
}
