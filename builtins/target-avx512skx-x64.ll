;;  Copyright (c) 2020-2026, Intel Corporation
;;
;;  SPDX-License-Identifier: BSD-3-Clause

define(`WIDTH',`64')
define(`MASK',`i1')
define(`ISA',`AVX512SKX')

include(`util.m4')

stdlib_core()
scans()
halfTypeGenericImplementation()

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; rcp/rsqrt declarations for half

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; Stub for mask conversion. LLVM's intrinsics want i1 mask, but we use i8

define i64 @__cast_mask_to_i64 (<WIDTH x MASK> %mask) alwaysinline {
  %mask_i64 = bitcast <WIDTH x i1> %mask to i64
  ret i64 %mask_i64
}

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; reductions

define i64 @__movmsk(<WIDTH x MASK> %mask) nounwind readnone alwaysinline {
  %res = call i64 @__cast_mask_to_i64 (<WIDTH x MASK> %mask)
  ret i64 %res
}

define i1 @__any(<WIDTH x MASK> %mask) nounwind readnone alwaysinline {
  %intmask = call i64 @__cast_mask_to_i64 (<WIDTH x MASK> %mask)
  %res = icmp ne i64 %intmask, 0
  ret i1 %res
}

define i1 @__all(<WIDTH x MASK> %mask) nounwind readnone alwaysinline {
  %intmask = call i64 @__cast_mask_to_i64 (<WIDTH x MASK> %mask)
  %res = icmp eq i64 %intmask, -1
  ret i1 %res
}

define i1 @__none(<WIDTH x MASK> %mask) nounwind readnone alwaysinline {
  %intmask = call i64 @__cast_mask_to_i64 (<WIDTH x MASK> %mask)
  %res = icmp eq i64 %intmask, 0
  ret i1 %res
}

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; broadcast/rotate/shift/shuffle

declare <32 x i16> @llvm.x86.avx512.vpermi2var.hi.512(<32 x i16> %a, <32 x i16> %idx, <32 x i16> %b)
define <64 x i16> @__shuffle_i16(<64 x i16> %input, <64 x i32> %perm) nounwind readnone alwaysinline {
  ; Split input into two 512-bit halves (32 x i16 each)
  %perm16 = trunc <64 x i32> %perm to <64 x i16>
  v64tov32(i16, %input, %low, %high)
  v64tov32(i16, %perm16, %perm_low, %perm_high)

  ; Two 512-bit VPERMI2W operations
  %result1 = call <32 x i16> @llvm.x86.avx512.vpermi2var.hi.512(<32 x i16> %low, <32 x i16> %perm_low, <32 x i16> %high)
  %result2 = call <32 x i16> @llvm.x86.avx512.vpermi2var.hi.512(<32 x i16> %low, <32 x i16> %perm_high, <32 x i16> %high)

  ; Concatenate results
  v32tov64(i16, %result1, %result2, %final)
  ret <64 x i16> %final
}

define <64 x i8> @__shuffle_i8(<64 x i8>, <64 x i32>) nounwind readnone alwaysinline {
  %vals = zext <64 x i8> %0 to <64 x i16>
  %res = call <64 x i16> @__shuffle_i16(<64 x i16> %vals, <64 x i32> %1)
  %res_i8 = trunc <64 x i16> %res to <64 x i8>
  ret <64 x i8> %res_i8
}

define <64 x half> @__shuffle_half(<64 x half>, <64 x i32>) nounwind readnone alwaysinline {
  %vals = bitcast <64 x half> %0 to <64 x i16>
  %res = call <64 x i16> @__shuffle_i16(<64 x i16> %vals, <64 x i32> %1)
  %res_half = bitcast <64 x i16> %res to <64 x half>
  ret <64 x half> %res_half
}

declare <64 x i32> @llvm.masked.gather.v64i32.v64p0(<64 x i32*>, i32, <64 x i1>, <64 x i32>)
define <64 x i32> @__shuffle_i32(<64 x i32> %input, <64 x i32> %perm) nounwind readnone alwaysinline {
  ; Store input vector to memory so we can gather from it
  %input_alloca = alloca [64 x i32], align 64
  %input_vec_ptr = bitcast [64 x i32]* %input_alloca to <64 x i32>*
  store <64 x i32> %input, <64 x i32>* %input_vec_ptr, align 64

  ; Create base pointer vector for gather operation
  %base_ptr_scalar = bitcast [64 x i32]* %input_alloca to i32*
  %base_ptr_vec = insertelement <64 x i32*> poison, i32* %base_ptr_scalar, i32 0
  %base_ptr_broadcast = shufflevector <64 x i32*> %base_ptr_vec, <64 x i32*> zeroinitializer, <64 x i32> zeroinitializer

  ; Create pointer vector
  %ptrs = getelementptr i32, <64 x i32*> %base_ptr_broadcast, <64 x i32> %perm

  ; Create mask for gather (all true)
  %true_val = insertelement <64 x i1> poison, i1 true, i32 0
  %mask_all = shufflevector <64 x i1> %true_val, <64 x i1> zeroinitializer, <64 x i32> zeroinitializer

  ; Perform the single gather operation
  %result = call <64 x i32> @llvm.masked.gather.v64i32.v64p0(<64 x i32*> %ptrs, i32 4, <64 x i1> %mask_all, <64 x i32> zeroinitializer)

  ret <64 x i32> %result
}

define <64 x float> @__shuffle_float(<64 x float> %input, <64 x i32> %perm) nounwind readnone alwaysinline {
  %input_i32 = bitcast <64 x float> %input to <64 x i32>
  %res_i32 = call <64 x i32> @__shuffle_i32(<64 x i32> %input_i32, <64 x i32> %perm)
  %res_float = bitcast <64 x i32> %res_i32 to <64 x float>
  ret <64 x float> %res_float
}

declare <64 x i64> @llvm.masked.gather.v64i64.v64p0(<64 x i64*>, i32, <64 x i1>, <64 x i64>)
define <64 x i64> @__shuffle_i64(<64 x i64> %input, <64 x i32> %perm) nounwind readnone alwaysinline {
  ; Store input vector to memory so we can gather from it
  %input_alloca = alloca [64 x i64], align 64
  %input_vec_ptr = bitcast [64 x i64]* %input_alloca to <64 x i64>*
  store <64 x i64> %input, <64 x i64>* %input_vec_ptr, align 64

  ; Create base pointer vector for gather operation
  %base_ptr_scalar = bitcast [64 x i64]* %input_alloca to i64*
  %base_ptr_vec = insertelement <64 x i64*> poison, i64* %base_ptr_scalar, i32 0
  %base_ptr_broadcast = shufflevector <64 x i64*> %base_ptr_vec, <64 x i64*> zeroinitializer, <64 x i32> zeroinitializer

  ; Create pointer vector
  %perm_i64 = sext <64 x i32> %perm to <64 x i64>
  %ptrs = getelementptr i64, <64 x i64*> %base_ptr_broadcast, <64 x i64> %perm_i64

  ; Create mask for gather (all true)
  %true_val = insertelement <64 x i1> poison, i1 true, i32 0
  %mask_all = shufflevector <64 x i1> %true_val, <64 x i1> zeroinitializer, <64 x i32> zeroinitializer

  ; Perform the single gather operation
  %result = call <64 x i64> @llvm.masked.gather.v64i64.v64p0(<64 x i64*> %ptrs, i32 8, <64 x i1> %mask_all, <64 x i64> zeroinitializer)

  ret <64 x i64> %result
}

define <64 x double> @__shuffle_double(<64 x double> %input, <64 x i32> %perm) nounwind readnone alwaysinline {
  %input_i64 = bitcast <64 x double> %input to <64 x i64>
  %res_i64 = call <64 x i64> @__shuffle_i64(<64 x i64> %input_i64, <64 x i32> %perm)
  %res_double = bitcast <64 x i64> %res_i64 to <64 x double>
  ret <64 x double> %res_double
}

define_shuffle2_const()
define_shuffle2()
define_vector_permutations()

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; aos/soa

aossoa()

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; half conversion routines

;; same as avx2 and avx512skx
;; TODO: hoist to some utility file?

declare <8 x float> @llvm.x86.vcvtph2ps.256(<8 x i16>) nounwind readnone
declare <8 x i16> @llvm.x86.vcvtps2ph.256(<8 x float>, i32) nounwind readnone

define float @__half_to_float_uniform(i16 %v) nounwind readnone alwaysinline {
  %v1 = bitcast i16 %v to <1 x i16>
  %vv = shufflevector <1 x i16> %v1, <1 x i16> poison,
           <8 x i32> <i32 0, i32 poison, i32 poison, i32 poison,
                      i32 poison, i32 poison, i32 poison, i32 poison>
  %rv = call <8 x float> @llvm.x86.vcvtph2ps.256(<8 x i16> %vv)
  %r = extractelement <8 x float> %rv, i32 0
  ret float %r
}

define i16 @__float_to_half_uniform(float %v) nounwind readnone alwaysinline {
  %v1 = bitcast float %v to <1 x float>
  %vv = shufflevector <1 x float> %v1, <1 x float> poison,
           <8 x i32> <i32 0, i32 poison, i32 poison, i32 poison,
                      i32 poison, i32 poison, i32 poison, i32 poison>
  ; round to nearest even
  %rv = call <8 x i16> @llvm.x86.vcvtps2ph.256(<8 x float> %vv, i32 0)
  %r = extractelement <8 x i16> %rv, i32 0
  ret i16 %r
}

declare <16 x float> @llvm.x86.avx512.mask.vcvtph2ps.512(<16 x i16> %source, <16 x float> %write_through, i16 %mask, i32) nounwind readonly
declare <16 x i16> @llvm.x86.avx512.mask.vcvtps2ph.512(<16 x float> %source, i32, <16 x i16> %write_through, i16 %mask) nounwind readonly

define <64 x float> @__half_to_float_varying(<64 x i16> %v) nounwind readnone alwaysinline {
  v64tov16(i16, %v, %v0, %v1, %v2, %v3)
  %r0 = call <16 x float> @llvm.x86.avx512.mask.vcvtph2ps.512(<16 x i16> %v0, <16 x float> poison, i16 -1, i32 4)
  %r1 = call <16 x float> @llvm.x86.avx512.mask.vcvtph2ps.512(<16 x i16> %v1, <16 x float> poison, i16 -1, i32 4)
  %r2 = call <16 x float> @llvm.x86.avx512.mask.vcvtph2ps.512(<16 x i16> %v2, <16 x float> poison, i16 -1, i32 4)
  %r3 = call <16 x float> @llvm.x86.avx512.mask.vcvtph2ps.512(<16 x i16> %v3, <16 x float> poison, i16 -1, i32 4)
  v16tov64(float, %r0, %r1, %r2, %r3, %r)
  ret <64 x float> %r
}

define <64 x i16> @__float_to_half_varying(<64 x float> %v) nounwind readnone alwaysinline {
  v64tov16(float, %v, %v0, %v1, %v2, %v3)
  %r0 = call <16 x i16> @llvm.x86.avx512.mask.vcvtps2ph.512(<16 x float> %v0, i32 0, <16 x i16> poison, i16 -1)
  %r1 = call <16 x i16> @llvm.x86.avx512.mask.vcvtps2ph.512(<16 x float> %v1, i32 0, <16 x i16> poison, i16 -1)
  %r2 = call <16 x i16> @llvm.x86.avx512.mask.vcvtps2ph.512(<16 x float> %v2, i32 0, <16 x i16> poison, i16 -1)
  %r3 = call <16 x i16> @llvm.x86.avx512.mask.vcvtps2ph.512(<16 x float> %v3, i32 0, <16 x i16> poison, i16 -1)
  v16tov64(i16, %r0, %r1, %r2, %r3, %r)
  ret <64 x i16> %r
}

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; fast math mode
fastMathFTZDAZ_x86()

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; min/max

declare i64 @__max_uniform_int64(i64, i64) nounwind readonly alwaysinline
declare i64 @__max_uniform_uint64(i64, i64) nounwind readonly alwaysinline
declare i64 @__min_uniform_int64(i64, i64) nounwind readonly alwaysinline
declare i64 @__min_uniform_uint64(i64, i64) nounwind readonly alwaysinline
declare i32 @__min_uniform_int32(i32, i32) nounwind readonly alwaysinline
declare i32 @__max_uniform_int32(i32, i32) nounwind readonly alwaysinline
declare i32 @__min_uniform_uint32(i32, i32) nounwind readonly alwaysinline
declare i32 @__max_uniform_uint32(i32, i32) nounwind readonly alwaysinline

;; TODO: these are from neon-common, need to make all of them standard utils.
;; TODO: ogt vs ugt?
define float @__max_uniform_float(float, float) nounwind readnone alwaysinline {
  %cmp = fcmp ugt float %0, %1
  %r = select i1 %cmp, float %0, float %1
  ret float %r
}

define float @__min_uniform_float(float, float) nounwind readnone alwaysinline {
  %cmp = fcmp ult float %0, %1
  %r = select i1 %cmp, float %0, float %1
  ret float %r
}

define double @__min_uniform_double(double, double) nounwind readnone alwaysinline {
  %cmp = fcmp olt double %0, %1
  %r = select i1 %cmp, double %0, double %1
  ret double %r
}

define double @__max_uniform_double(double, double) nounwind readnone alwaysinline {
  %cmp = fcmp ogt double %0, %1
  %r = select i1 %cmp, double %0, double %1
  ret double %r
}

define <WIDTH x i64> @__min_varying_int64(<WIDTH x i64>, <WIDTH x i64>) nounwind readnone alwaysinline {
  %m = icmp slt <WIDTH x i64> %0, %1
  %r = select <WIDTH x i1> %m, <WIDTH x i64> %0, <WIDTH x i64> %1
  ret <WIDTH x i64> %r
}

define <WIDTH x i64> @__max_varying_int64(<WIDTH x i64>, <WIDTH x i64>) nounwind readnone alwaysinline {
  %m = icmp sgt <WIDTH x i64> %0, %1
  %r = select <WIDTH x i1> %m, <WIDTH x i64> %0, <WIDTH x i64> %1
  ret <WIDTH x i64> %r
}

define <WIDTH x i64> @__min_varying_uint64(<WIDTH x i64>, <WIDTH x i64>) nounwind readnone alwaysinline {
  %m = icmp ult <WIDTH x i64> %0, %1
  %r = select <WIDTH x i1> %m, <WIDTH x i64> %0, <WIDTH x i64> %1
  ret <WIDTH x i64> %r
}

define <WIDTH x i64> @__max_varying_uint64(<WIDTH x i64>, <WIDTH x i64>) nounwind readnone alwaysinline {
  %m = icmp ugt <WIDTH x i64> %0, %1
  %r = select <WIDTH x i1> %m, <WIDTH x i64> %0, <WIDTH x i64> %1
  ret <WIDTH x i64> %r
}

define <WIDTH x double> @__min_varying_double(<WIDTH x double>,
                                              <WIDTH x double>) nounwind readnone alwaysinline {
  %m = fcmp olt <WIDTH x double> %0, %1
  %r = select <WIDTH x i1> %m, <WIDTH x double> %0, <WIDTH x double> %1
  ret <WIDTH x double> %r
}

define <WIDTH x double> @__max_varying_double(<WIDTH x double>,
                                              <WIDTH x double>) nounwind readnone alwaysinline {
  %m = fcmp ogt <WIDTH x double> %0, %1
  %r = select <WIDTH x i1> %m, <WIDTH x double> %0, <WIDTH x double> %1
  ret <WIDTH x double> %r
}

;; int32/uint32/float versions
define <WIDTH x i32> @__min_varying_int32(<WIDTH x i32>, <WIDTH x i32>) nounwind readnone alwaysinline {
  %m = icmp slt <WIDTH x i32> %0, %1
  %r = select <WIDTH x i1> %m, <WIDTH x i32> %0, <WIDTH x i32> %1
  ret <WIDTH x i32> %r
}

define <WIDTH x i32> @__max_varying_int32(<WIDTH x i32>, <WIDTH x i32>) nounwind readnone alwaysinline {
  %m = icmp sgt <WIDTH x i32> %0, %1
  %r = select <WIDTH x i1> %m, <WIDTH x i32> %0, <WIDTH x i32> %1
  ret <WIDTH x i32> %r
}

define <WIDTH x i32> @__min_varying_uint32(<WIDTH x i32>, <WIDTH x i32>) nounwind readnone alwaysinline {
  %m = icmp ult <WIDTH x i32> %0, %1
  %r = select <WIDTH x i1> %m, <WIDTH x i32> %0, <WIDTH x i32> %1
  ret <WIDTH x i32> %r
}

define <WIDTH x i32> @__max_varying_uint32(<WIDTH x i32>, <WIDTH x i32>) nounwind readnone alwaysinline {
  %m = icmp ugt <WIDTH x i32> %0, %1
  %r = select <WIDTH x i1> %m, <WIDTH x i32> %0, <WIDTH x i32> %1
  ret <WIDTH x i32> %r
}

define <WIDTH x float> @__min_varying_float(<WIDTH x float>,
                                            <WIDTH x float>) nounwind readnone alwaysinline {
  %m = fcmp olt <WIDTH x float> %0, %1
  %r = select <WIDTH x i1> %m, <WIDTH x float> %0, <WIDTH x float> %1
  ret <WIDTH x float> %r
}

define <WIDTH x float> @__max_varying_float(<WIDTH x float>,
                                            <WIDTH x float>) nounwind readnone alwaysinline {
  %m = fcmp ogt <WIDTH x float> %0, %1
  %r = select <WIDTH x i1> %m, <WIDTH x float> %0, <WIDTH x float> %1
  ret <WIDTH x float> %r
}

;; sqrt/rsqrt/rcp
;; TODO: need to use intrinsics and N-R approximation.

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; svml

include(`svml.m4')
svml(ISA)

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; reductions

;; float
;; TODO: __reduce_add_float may use hadd
define internal <64 x float> @__add_varying_float(<64 x float>,
                                                  <64 x float>) nounwind readnone alwaysinline {
  %s = fadd <64 x float> %0, %1
  ret <64 x float> %s
}

define internal float @__add_uniform_float(float, float) nounwind readnone alwaysinline {
  %s = fadd float %0, %1
  ret float %s
}

define float @__reduce_add_float(<64 x float>) nounwind readonly alwaysinline {
  reduce64(float, @__add_varying_float, @__add_uniform_float)
}

define float @__reduce_min_float(<64 x float>) nounwind readnone alwaysinline {
  reduce64(float, @__min_varying_float, @__min_uniform_float)
}

define float @__reduce_max_float(<64 x float>) nounwind readnone alwaysinline {
  reduce64(float, @__max_varying_float, @__max_uniform_float)
}

;; 32 bit min/max
define i32 @__reduce_min_int32(<64 x i32>) nounwind readnone alwaysinline {
  reduce64(i32, @__min_varying_int32, @__min_uniform_int32)
}

define i32 @__reduce_max_int32(<64 x i32>) nounwind readnone alwaysinline {
  reduce64(i32, @__max_varying_int32, @__max_uniform_int32)
}


define i32 @__reduce_min_uint32(<64 x i32>) nounwind readnone alwaysinline {
  reduce64(i32, @__min_varying_uint32, @__min_uniform_uint32)
}

define i32 @__reduce_max_uint32(<64 x i32>) nounwind readnone alwaysinline {
  reduce64(i32, @__max_varying_uint32, @__max_uniform_uint32)
}

;; double

define internal <64 x double> @__add_varying_double(<64 x double>,
                                                   <64 x double>) nounwind readnone alwaysinline {
  %s = fadd <64 x double> %0, %1
  ret <64 x double> %s
}

define internal double @__add_uniform_double(double, double) nounwind readnone alwaysinline {
  %s = fadd double %0, %1
  ret double %s
}

define double @__reduce_add_double(<64 x double>) nounwind readonly alwaysinline {
  reduce64(double, @__add_varying_double, @__add_uniform_double)
}

define double @__reduce_min_double(<64 x double>) nounwind readnone alwaysinline {
  reduce64(double, @__min_varying_double, @__min_uniform_double)
}

define double @__reduce_max_double(<64 x double>) nounwind readnone alwaysinline {
  reduce64(double, @__max_varying_double, @__max_uniform_double)
}

;; int64

define i64 @__reduce_min_int64(<64 x i64>) nounwind readnone alwaysinline {
  reduce64(i64, @__min_varying_int64, @__min_uniform_int64)
}

define i64 @__reduce_max_int64(<64 x i64>) nounwind readnone alwaysinline {
  reduce64(i64, @__max_varying_int64, @__max_uniform_int64)
}

define i64 @__reduce_min_uint64(<64 x i64>) nounwind readnone alwaysinline {
  reduce64(i64, @__min_varying_uint64, @__min_uniform_uint64)
}

define i64 @__reduce_max_uint64(<64 x i64>) nounwind readnone alwaysinline {
  reduce64(i64, @__max_varying_uint64, @__max_uniform_uint64)
}

declare void @__masked_store_blend_i8(<WIDTH x i8>* nocapture, <WIDTH x i8>, <WIDTH x i1>) nounwind alwaysinline
declare void @__masked_store_blend_i16(<WIDTH x i16>* nocapture, <WIDTH x i16>, <WIDTH x i1>) nounwind alwaysinline
declare void @__masked_store_blend_i32(<WIDTH x i32>* nocapture, <WIDTH x i32>, <WIDTH x i1>) nounwind alwaysinline
declare void @__masked_store_blend_i64(<WIDTH x i64>* nocapture, <WIDTH x i64>, <WIDTH x i1>) nounwind alwaysinline

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; gather/scatter

define_scalarized_gathers(i8)
define_scalarized_gathers(i8, generic)
define_scalarized_gathers(i16)
define_scalarized_gathers(i16, generic)
define_scalarized_gathers(half)
define_scalarized_gathers(half, generic)
define_scalarized_gathers(i32)
define_scalarized_gathers(i32, generic)
define_scalarized_gathers(float)
define_scalarized_gathers(float, generic)
define_scalarized_gathers(i64)
define_scalarized_gathers(i64, generic)
define_scalarized_gathers(double)
define_scalarized_gathers(double, generic)

define(`scatterbo32_64', `
define void @__scatter_base_offsets32_$1(i8* %ptr, i32 %scale, <WIDTH x i32> %offsets,
                                         <WIDTH x $1> %vals, <WIDTH x MASK> %mask) nounwind {
  call void @__scatter_factored_base_offsets32_$1(i8* %ptr, <WIDTH x i32> %offsets,
      i32 %scale, <WIDTH x i32> zeroinitializer, <WIDTH x $1> %vals, <WIDTH x MASK> %mask)
  ret void
}

define void @__scatter_base_offsets64_$1(i8* %ptr, i32 %scale, <WIDTH x i64> %offsets,
                                         <WIDTH x $1> %vals, <WIDTH x MASK> %mask) nounwind {
  call void @__scatter_factored_base_offsets64_$1(i8* %ptr, <WIDTH x i64> %offsets,
      i32 %scale, <WIDTH x i64> zeroinitializer, <WIDTH x $1> %vals, <WIDTH x MASK> %mask)
  ret void
}
')

define_scalarized_factored_scatters(i8)
define_scalarized_scatters(i8, generic)
define_scalarized_scatters(i8)
define_scalarized_factored_scatters(i16)
define_scalarized_scatters(i16, generic)
define_scalarized_scatters(i16)
define_scalarized_factored_scatters(half)
define_scalarized_scatters(half, generic)
define_scalarized_scatters(half)
define_scalarized_factored_scatters(i32)
define_scalarized_scatters(i32, generic)
define_scalarized_scatters(i32)
define_scalarized_factored_scatters(float)
define_scalarized_scatters(float, generic)
define_scalarized_scatters(float)
define_scalarized_factored_scatters(i64)
define_scalarized_scatters(i64, generic)
define_scalarized_scatters(i64)
define_scalarized_factored_scatters(double)
define_scalarized_scatters(double, generic)
define_scalarized_scatters(double)

scatterbo32_64(i8)
scatterbo32_64(i16)
scatterbo32_64(half)
scatterbo32_64(i32)
scatterbo32_64(float)
scatterbo32_64(i64)
scatterbo32_64(double)

;; TODO better intrinsic implementation is available
packed_load_and_store(FALSE)

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; prefetch

;; TODO: need to defined with intrinsics.
define_prefetches()

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; int8/int16 builtins

define_avgs()

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; reciprocals in double precision, if supported

saturation_arithmetic_novec()

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; dot product

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; popcnt

declare <WIDTH x i32> @llvm.ctpop.TYPE_SUFFIX(i32)(<WIDTH x i32>) nounwind readnone
declare <WIDTH x i64> @llvm.ctpop.TYPE_SUFFIX(i64)(<WIDTH x i64>) nounwind readnone
declare <8 x i64> @llvm.ctpop.v8i64(<8 x i64>) nounwind readnone
declare <8 x i64> @llvm.x86.avx512.vpermi2var.q.512(<8 x i64>, <8 x i64>, <8 x i64>) nounwind readnone
declare i1 @llvm.is.constant.i1(i1) nounwind readnone

define <WIDTH x i32> @__popcnt_int32_varying(<WIDTH x i32> %0, <WIDTH x MASK> %mask) nounwind readnone alwaysinline {
  %call = call <WIDTH x i32> @llvm.ctpop.TYPE_SUFFIX(i32)(<WIDTH x i32> %0)
  %masked = select <WIDTH x i1> %mask, <WIDTH x i32> %call, <WIDTH x i32> zeroinitializer
  ret <WIDTH x i32> %masked
}

;; Count the bits in each i64 lane, keep the low 32 bits, and zero inactive lanes.
;; If LLVM can prove the odd lanes are inactive, gather the even lanes with
;; VPERMI2Q before counting. Each count fits in 32 bits, so its upper half
;; supplies the zero for the next odd lane.
;; VPERMI2D and VPERMI2Q instruction reference.
;; https://www.felixcloutier.com/x86/vpermi2w:vpermi2d:vpermi2q:vpermi2ps:vpermi2pd
define <WIDTH x i32> @__popcnt_int64_varying(<WIDTH x i64> %0, <WIDTH x MASK> %mask) nounwind readnone alwaysinline {
  %mask_i64 = bitcast <WIDTH x i1> %mask to i64
  %odd_bits = and i64 %mask_i64, -6148914691236517206
  %odd_zero = icmp eq i64 %odd_bits, 0
  %is_const = call i1 @llvm.is.constant.i1(i1 %odd_zero)
  %use_even = and i1 %is_const, %odd_zero
  br i1 %use_even, label %even_only, label %full_vec

even_only:
  %ev_lo_0 = shufflevector <64 x i64> %0, <64 x i64> poison,
      <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %ev_hi_0 = shufflevector <64 x i64> %0, <64 x i64> poison,
      <8 x i32> <i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  %ev_in_0 = call <8 x i64> @llvm.x86.avx512.vpermi2var.q.512(
      <8 x i64> %ev_lo_0,
      <8 x i64> <i64 0, i64 2, i64 4, i64 6, i64 8, i64 10, i64 12, i64 14>,
      <8 x i64> %ev_hi_0)
  %ev_pop_0 = call <8 x i64> @llvm.ctpop.v8i64(<8 x i64> %ev_in_0)
  %ev_i32_0 = bitcast <8 x i64> %ev_pop_0 to <16 x i32>
  %ev_m_0 = shufflevector <64 x i1> %mask, <64 x i1> poison,
      <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7,
                  i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  %ev_sc_0 = select <16 x i1> %ev_m_0, <16 x i32> %ev_i32_0, <16 x i32> zeroinitializer
  %ev_lo_1 = shufflevector <64 x i64> %0, <64 x i64> poison,
      <8 x i32> <i32 16, i32 17, i32 18, i32 19, i32 20, i32 21, i32 22, i32 23>
  %ev_hi_1 = shufflevector <64 x i64> %0, <64 x i64> poison,
      <8 x i32> <i32 24, i32 25, i32 26, i32 27, i32 28, i32 29, i32 30, i32 31>
  %ev_in_1 = call <8 x i64> @llvm.x86.avx512.vpermi2var.q.512(
      <8 x i64> %ev_lo_1,
      <8 x i64> <i64 0, i64 2, i64 4, i64 6, i64 8, i64 10, i64 12, i64 14>,
      <8 x i64> %ev_hi_1)
  %ev_pop_1 = call <8 x i64> @llvm.ctpop.v8i64(<8 x i64> %ev_in_1)
  %ev_i32_1 = bitcast <8 x i64> %ev_pop_1 to <16 x i32>
  %ev_m_1 = shufflevector <64 x i1> %mask, <64 x i1> poison,
      <16 x i32> <i32 16, i32 17, i32 18, i32 19, i32 20, i32 21, i32 22, i32 23,
                  i32 24, i32 25, i32 26, i32 27, i32 28, i32 29, i32 30, i32 31>
  %ev_sc_1 = select <16 x i1> %ev_m_1, <16 x i32> %ev_i32_1, <16 x i32> zeroinitializer
  %ev_lo_2 = shufflevector <64 x i64> %0, <64 x i64> poison,
      <8 x i32> <i32 32, i32 33, i32 34, i32 35, i32 36, i32 37, i32 38, i32 39>
  %ev_hi_2 = shufflevector <64 x i64> %0, <64 x i64> poison,
      <8 x i32> <i32 40, i32 41, i32 42, i32 43, i32 44, i32 45, i32 46, i32 47>
  %ev_in_2 = call <8 x i64> @llvm.x86.avx512.vpermi2var.q.512(
      <8 x i64> %ev_lo_2,
      <8 x i64> <i64 0, i64 2, i64 4, i64 6, i64 8, i64 10, i64 12, i64 14>,
      <8 x i64> %ev_hi_2)
  %ev_pop_2 = call <8 x i64> @llvm.ctpop.v8i64(<8 x i64> %ev_in_2)
  %ev_i32_2 = bitcast <8 x i64> %ev_pop_2 to <16 x i32>
  %ev_m_2 = shufflevector <64 x i1> %mask, <64 x i1> poison,
      <16 x i32> <i32 32, i32 33, i32 34, i32 35, i32 36, i32 37, i32 38, i32 39,
                  i32 40, i32 41, i32 42, i32 43, i32 44, i32 45, i32 46, i32 47>
  %ev_sc_2 = select <16 x i1> %ev_m_2, <16 x i32> %ev_i32_2, <16 x i32> zeroinitializer
  %ev_lo_3 = shufflevector <64 x i64> %0, <64 x i64> poison,
      <8 x i32> <i32 48, i32 49, i32 50, i32 51, i32 52, i32 53, i32 54, i32 55>
  %ev_hi_3 = shufflevector <64 x i64> %0, <64 x i64> poison,
      <8 x i32> <i32 56, i32 57, i32 58, i32 59, i32 60, i32 61, i32 62, i32 63>
  %ev_in_3 = call <8 x i64> @llvm.x86.avx512.vpermi2var.q.512(
      <8 x i64> %ev_lo_3,
      <8 x i64> <i64 0, i64 2, i64 4, i64 6, i64 8, i64 10, i64 12, i64 14>,
      <8 x i64> %ev_hi_3)
  %ev_pop_3 = call <8 x i64> @llvm.ctpop.v8i64(<8 x i64> %ev_in_3)
  %ev_i32_3 = bitcast <8 x i64> %ev_pop_3 to <16 x i32>
  %ev_m_3 = shufflevector <64 x i1> %mask, <64 x i1> poison,
      <16 x i32> <i32 48, i32 49, i32 50, i32 51, i32 52, i32 53, i32 54, i32 55,
                  i32 56, i32 57, i32 58, i32 59, i32 60, i32 61, i32 62, i32 63>
  %ev_sc_3 = select <16 x i1> %ev_m_3, <16 x i32> %ev_i32_3, <16 x i32> zeroinitializer
  %ev_01 = shufflevector <16 x i32> %ev_sc_0, <16 x i32> %ev_sc_1,
      <32 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7,
                  i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15,
                  i32 16, i32 17, i32 18, i32 19, i32 20, i32 21, i32 22, i32 23,
                  i32 24, i32 25, i32 26, i32 27, i32 28, i32 29, i32 30, i32 31>
  %ev_23 = shufflevector <16 x i32> %ev_sc_2, <16 x i32> %ev_sc_3,
      <32 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7,
                  i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15,
                  i32 16, i32 17, i32 18, i32 19, i32 20, i32 21, i32 22, i32 23,
                  i32 24, i32 25, i32 26, i32 27, i32 28, i32 29, i32 30, i32 31>
  %res_even = shufflevector <32 x i32> %ev_01, <32 x i32> %ev_23,
      <64 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7,
                  i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15,
                  i32 16, i32 17, i32 18, i32 19, i32 20, i32 21, i32 22, i32 23,
                  i32 24, i32 25, i32 26, i32 27, i32 28, i32 29, i32 30, i32 31,
                  i32 32, i32 33, i32 34, i32 35, i32 36, i32 37, i32 38, i32 39,
                  i32 40, i32 41, i32 42, i32 43, i32 44, i32 45, i32 46, i32 47,
                  i32 48, i32 49, i32 50, i32 51, i32 52, i32 53, i32 54, i32 55,
                  i32 56, i32 57, i32 58, i32 59, i32 60, i32 61, i32 62, i32 63>
  ret <WIDTH x i32> %res_even

full_vec:
  %call = call <WIDTH x i64> @llvm.ctpop.TYPE_SUFFIX(i64)(<WIDTH x i64> %0)
  %trunc = trunc <WIDTH x i64> %call to <WIDTH x i32>
  %masked = select <WIDTH x i1> %mask, <WIDTH x i32> %trunc, <WIDTH x i32> zeroinitializer
  ret <WIDTH x i32> %masked
}

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; parallel bit deposit/extract

bmi2_pdep_pext()
