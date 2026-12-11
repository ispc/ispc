;;  Copyright (c) 2024-2026, Intel Corporation
;;
;;  SPDX-License-Identifier: BSD-3-Clause

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; Same target as target-avx2-i32x16 but without native VNNI

define(`ISA',`AVX2')
define(`WIDTH',`16')
define(`MASK',`i32')
include(`util.m4')

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; Macros

; $1: type
; $2: var base name
define(`extract_4s', `
  %$2_1 = shufflevector <16 x $1> %$2, <16 x $1> poison, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  %$2_2 = shufflevector <16 x $1> %$2, <16 x $1> poison, <4 x i32> <i32 4, i32 5, i32 6, i32 7>
  %$2_3 = shufflevector <16 x $1> %$2, <16 x $1> poison, <4 x i32> <i32 8, i32 9, i32 10, i32 11>
  %$2_4 = shufflevector <16 x $1> %$2, <16 x $1> poison, <4 x i32> <i32 12, i32 13, i32 14, i32 15>
')

; $1: type
; $2: var base name
define(`extract_8s', `
  %$2_1 = shufflevector <16 x $1> %$2, <16 x $1> poison,
                    <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %$2_2 = shufflevector <16 x $1> %$2, <16 x $1> poison,
                    <8 x i32> <i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
')

; $1: element type
; $2: ret name
; $3: v1
; $4: v2
define(`assemble_8s', `
  %$2 = shufflevector <8 x $1> %$3, <8 x $1> %$4,
                      <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7,
                                  i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
')

; $1: element type
; $2: ret name
; $3: v1
; $4: v2
; $5: v3
; $6: v4
define(`assemble_4s', `
  %$2_1 = shufflevector <4 x $1> %$3, <4 x $1> %$4,
                    <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %$2_2 = shufflevector <4 x $1> %$5, <4 x $1> %$6,
                    <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  assemble_8s($1, $2, $2_1, $2_2)
')

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;

declare void @__masked_store_blend_i32(<16 x i32>* nocapture, <16 x i32>, 
                                      <16 x i32>) nounwind alwaysinline
declare void @__masked_store_blend_i64(<16 x i64>* nocapture %ptr, <16 x i64> %newi64, 
                                      <16 x i32> %mask) nounwind alwaysinline
declare i64 @__movmsk(<16 x i32>) nounwind readnone alwaysinline

declare i1 @__is_compile_time_constant_mask(<WIDTH x MASK> %mask)
declare i1 @__is_compile_time_constant_uniform_int32(i32)
declare i1 @__is_compile_time_constant_varying_int32(<WIDTH x i32>)

rdrand_definition()

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; optimized shuf version

shuffle1(i8)
shuffle1(i16)
shuffle1(half)
shuffle1(double)
shuffle1(i64)

declare <8 x i32> @llvm.x86.avx2.permd(<8 x i32>, <8 x i32>)
define <16 x i32> @__shuffle_i32(<16 x i32> %v, <16 x i32> %i) nounwind readnone alwaysinline {
  extract_8s(i32, v)
  extract_8s(i32, i)

  %perm_1 = call <8 x i32> @llvm.x86.avx2.permd(<8 x i32> %v_1, <8 x i32> %i_1)
  %perm_2 = call <8 x i32> @llvm.x86.avx2.permd(<8 x i32> %v_2, <8 x i32> %i_1)
  %mask_1 = icmp slt <8 x i32> %i_1, <i32 8, i32 8, i32 8, i32 8, i32 8, i32 8, i32 8, i32 8>
  %res_1 = select <8 x i1> %mask_1, <8 x i32> %perm_1, <8 x i32> %perm_2

  %perm_3 = call <8 x i32> @llvm.x86.avx2.permd(<8 x i32> %v_1, <8 x i32> %i_2)
  %perm_4 = call <8 x i32> @llvm.x86.avx2.permd(<8 x i32> %v_2, <8 x i32> %i_2)
  %mask_2 = icmp slt <8 x i32> %i_2, <i32 8, i32 8, i32 8, i32 8, i32 8, i32 8, i32 8, i32 8>
  %res_2 = select <8 x i1> %mask_2, <8 x i32> %perm_3, <8 x i32> %perm_4

  assemble_8s(i32, res, res_1, res_2)
  ret <16 x i32> %res
}

declare <8 x float> @llvm.x86.avx2.permps(<8 x float>, <8 x i32>)
define <16 x float> @__shuffle_float(<16 x float> %v, <16 x i32> %i) nounwind readnone alwaysinline {
  extract_8s(float, v)
  extract_8s(i32, i)

  %perm_1 = call <8 x float> @llvm.x86.avx2.permps(<8 x float> %v_1, <8 x i32> %i_1)
  %perm_2 = call <8 x float> @llvm.x86.avx2.permps(<8 x float> %v_2, <8 x i32> %i_1)
  %mask_1 = icmp slt <8 x i32> %i_1, <i32 8, i32 8, i32 8, i32 8, i32 8, i32 8, i32 8, i32 8>
  %res_1 = select <8 x i1> %mask_1, <8 x float> %perm_1, <8 x float> %perm_2

  %perm_3 = call <8 x float> @llvm.x86.avx2.permps(<8 x float> %v_1, <8 x i32> %i_2)
  %perm_4 = call <8 x float> @llvm.x86.avx2.permps(<8 x float> %v_2, <8 x i32> %i_2)
  %mask_2 = icmp slt <8 x i32> %i_2, <i32 8, i32 8, i32 8, i32 8, i32 8, i32 8, i32 8, i32 8>
  %res_2 = select <8 x i1> %mask_2, <8 x float> %perm_3, <8 x float> %perm_4

  assemble_8s(float, res, res_1, res_2)
  ret <16 x float> %res
}

define_shuffle2_const()

shuffle2(i8)
shuffle2(i16)
shuffle2(half)
shuffle2(double)
shuffle2(i64)

define <WIDTH x i32> @__shuffle2_i32(<WIDTH x i32>, <WIDTH x i32>, <WIDTH x i32>) nounwind readnone alwaysinline {
  %isc = call i1 @__is_compile_time_constant_varying_int32(<WIDTH x i32> %2)
  br i1 %isc, label %is_const, label %not_const

is_const:
  %res_const = tail call <WIDTH x i32> @__shuffle2_const_i32(<WIDTH x i32> %0, <WIDTH x i32> %1, <WIDTH x i32> %2)
  ret <WIDTH x i32> %res_const

not_const:
  %v1 = call <WIDTH x i32> @__shuffle_i32(<WIDTH x i32> %0, <WIDTH x i32> %2)
  %perm2 = sub <WIDTH x i32> %2, const_vector(i32, WIDTH)
  %v2 = call <WIDTH x i32> @__shuffle_i32(<WIDTH x i32> %1, <WIDTH x i32> %perm2)
  %mask = icmp slt <WIDTH x i32> %2, const_vector(i32, WIDTH)
  %res = select <WIDTH x i1> %mask, <WIDTH x i32> %v1, <WIDTH x i32> %v2
  ret <WIDTH x i32> %res
}

define <WIDTH x float> @__shuffle2_float(<WIDTH x float>, <WIDTH x float>, <WIDTH x i32>) nounwind readnone alwaysinline {
  %isc = call i1 @__is_compile_time_constant_varying_int32(<WIDTH x i32> %2)
  br i1 %isc, label %is_const, label %not_const

is_const:
  %res_const = tail call <WIDTH x float> @__shuffle2_const_float(<WIDTH x float> %0, <WIDTH x float> %1, <WIDTH x i32> %2)
  ret <WIDTH x float> %res_const

not_const:
  %v1 = call <WIDTH x float> @__shuffle_float(<WIDTH x float> %0, <WIDTH x i32> %2)
  %perm2 = sub <WIDTH x i32> %2, const_vector(i32, WIDTH)
  %v2 = call <WIDTH x float> @__shuffle_float(<WIDTH x float> %1, <WIDTH x i32> %perm2)
  %mask = icmp slt <WIDTH x i32> %2, const_vector(i32, WIDTH)
  %res = select <WIDTH x i1> %mask, <WIDTH x float> %v1, <WIDTH x float> %v2
  ret <WIDTH x float> %res
}

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; int min/max

declare <8 x i32> @llvm.x86.avx2.pmins.d(<8 x i32>, <8 x i32>) nounwind readonly
declare <8 x i32> @llvm.x86.avx2.pmaxs.d(<8 x i32>, <8 x i32>) nounwind readonly

define <16 x i32> @__min_varying_int32(<16 x i32>, <16 x i32>) nounwind readonly alwaysinline {
  binary8to16(m, i32, @llvm.x86.avx2.pmins.d, %0, %1)
  ret <16 x i32> %m
}

define <16 x i32> @__max_varying_int32(<16 x i32>, <16 x i32>) nounwind readonly alwaysinline {
  binary8to16(m, i32, @llvm.x86.avx2.pmaxs.d, %0, %1)
  ret <16 x i32> %m
}

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; unsigned int min/max

declare <8 x i32> @llvm.x86.avx2.pminu.d(<8 x i32>, <8 x i32>) nounwind readonly
declare <8 x i32> @llvm.x86.avx2.pmaxu.d(<8 x i32>, <8 x i32>) nounwind readonly

define <16 x i32> @__min_varying_uint32(<16 x i32>, <16 x i32>) nounwind readonly alwaysinline {
  binary8to16(m, i32, @llvm.x86.avx2.pminu.d, %0, %1)
  ret <16 x i32> %m
}

define <16 x i32> @__max_varying_uint32(<16 x i32>, <16 x i32>) nounwind readonly alwaysinline {
  binary8to16(m, i32, @llvm.x86.avx2.pmaxu.d, %0, %1)
  ret <16 x i32> %m
}

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; float/half conversions

declare <8 x float> @llvm.x86.vcvtph2ps.256(<8 x i16>) nounwind readnone
; 0 is round nearest even
declare <8 x i16> @llvm.x86.vcvtps2ph.256(<8 x float>, i32) nounwind readnone

define <16 x float> @__half_to_float_varying(<16 x i16> %v) nounwind readnone {
  %r_0 = shufflevector <16 x i16> %v, <16 x i16> poison,
             <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %vr_0 = call <8 x float> @llvm.x86.vcvtph2ps.256(<8 x i16> %r_0)
  %r_1 = shufflevector <16 x i16> %v, <16 x i16> poison,
             <8 x i32> <i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  %vr_1 = call <8 x float> @llvm.x86.vcvtph2ps.256(<8 x i16> %r_1)
  %r = shufflevector <8 x float> %vr_0, <8 x float> %vr_1, 
           <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7,
                       i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  ret <16 x float> %r
}

define <16 x i16> @__float_to_half_varying(<16 x float> %v) nounwind readnone {
  %r_0 = shufflevector <16 x float> %v, <16 x float> poison,
             <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %vr_0 = call <8 x i16> @llvm.x86.vcvtps2ph.256(<8 x float> %r_0, i32 0)
  %r_1 = shufflevector <16 x float> %v, <16 x float> poison,
             <8 x i32> <i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  %vr_1 = call <8 x i16> @llvm.x86.vcvtps2ph.256(<8 x float> %r_1, i32 0)
  %r = shufflevector <8 x i16> %vr_0, <8 x i16> %vr_1, 
           <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7,
                       i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  ret <16 x i16> %r
}

define float @__half_to_float_uniform(i16 %v) nounwind readnone {
  %v1 = bitcast i16 %v to <1 x i16>
  %vv = shufflevector <1 x i16> %v1, <1 x i16> poison,
           <8 x i32> <i32 0, i32 poison, i32 poison, i32 poison,
                      i32 poison, i32 poison, i32 poison, i32 poison>
  %rv = call <8 x float> @llvm.x86.vcvtph2ps.256(<8 x i16> %vv)
  %r = extractelement <8 x float> %rv, i32 0
  ret float %r
}

define i16 @__float_to_half_uniform(float %v) nounwind readnone {
  %v1 = bitcast float %v to <1 x float>
  %vv = shufflevector <1 x float> %v1, <1 x float> poison,
           <8 x i32> <i32 0, i32 poison, i32 poison, i32 poison,
                      i32 poison, i32 poison, i32 poison, i32 poison>
  ; round to nearest even
  %rv = call <8 x i16> @llvm.x86.vcvtps2ph.256(<8 x float> %vv, i32 0)
  %r = extractelement <8 x i16> %rv, i32 0
  ret i16 %r
}


;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; gather

declare void @llvm.trap() noreturn nounwind

;; The general gathers of the element types without a gather instruction, and
;; the generic gathers that --opt=disable-gathers uses. The compiler lowers the
;; base+offsets and factored forms of the emulated gathers itself.
define_scalarized_gathers(i8)
define_scalarized_gathers(i8, generic)
define_scalarized_gathers(i16)
define_scalarized_gathers(i16, generic)
define_scalarized_gathers(half)
define_scalarized_gathers(half, generic)
define_scalarized_gathers(i32, generic)
define_scalarized_gathers(float, generic)
define_scalarized_gathers(i64, generic)
define_scalarized_gathers(double, generic)

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; int32 gathers

declare <8 x i32> @llvm.x86.avx2.gather.d.d.256(<8 x i32> %target, i8 * %ptr,
                       <8 x i32> %indices, <8 x i32> %mask, i8 %scale) readonly nounwind
declare <4 x i32> @llvm.x86.avx2.gather.q.d.256(<4 x i32> %target, i8 * %ptr,
                       <4 x i64> %indices, <4 x i32> %mask, i8 %scale) readonly nounwind

define <16 x i32> @__gather_base_offsets32_i32(i8 * %ptr, i32 %scale, <16 x i32> %offsets,
                             <16 x i32> %vecmask) nounwind readonly alwaysinline {
  extract_8s(i32, offsets)
  extract_8s(i32, vecmask)

  convert_scale_to_const(v1, llvm.x86.avx2.gather.d.d.256, 8, i32, ptr, offsets_1, i32, vecmask_1, i32, scale, i8)
  convert_scale_to_const(v2, llvm.x86.avx2.gather.d.d.256, 8, i32, ptr, offsets_2, i32, vecmask_2, i32, scale, i8)

  assemble_8s(i32, v, v1, v2)

  ret <16 x i32> %v
}


define <16 x i32> @__gather_base_offsets64_i32(i8 * %ptr,
                             i32 %scale, <16 x i64> %offsets,
                             <16 x i32> %vecmask) nounwind readonly alwaysinline {

  extract_4s(i32, vecmask)
  extract_4s(i64, offsets)

  convert_scale_to_const(v1, llvm.x86.avx2.gather.q.d.256, 4, i32, ptr, offsets_1, i64, vecmask_1, i32, scale, i8)
  convert_scale_to_const(v2, llvm.x86.avx2.gather.q.d.256, 4, i32, ptr, offsets_2, i64, vecmask_2, i32, scale, i8)
  convert_scale_to_const(v3, llvm.x86.avx2.gather.q.d.256, 4, i32, ptr, offsets_3, i64, vecmask_3, i32, scale, i8)
  convert_scale_to_const(v4, llvm.x86.avx2.gather.q.d.256, 4, i32, ptr, offsets_4, i64, vecmask_4, i32, scale, i8)

  assemble_4s(i32, v, v1, v2, v3, v4)

  ret <16 x i32> %v
}


define <16 x i32> @__gather32_i32(<16 x i32> %ptrs, 
                                  <16 x i32> %vecmask) nounwind readonly alwaysinline {
  extract_8s(i32, ptrs)
  extract_8s(i32, vecmask)

  %v1 = call <8 x i32> @llvm.x86.avx2.gather.d.d.256(<8 x i32> poison, i8 * null,
                       <8 x i32> %ptrs_1, <8 x i32> %vecmask_1, i8 1)
  %v2 = call <8 x i32> @llvm.x86.avx2.gather.d.d.256(<8 x i32> poison, i8 * null,
                       <8 x i32> %ptrs_2, <8 x i32> %vecmask_2, i8 1)

  assemble_8s(i32, v, v1, v2)

  ret <16 x i32> %v
}


define <16 x i32> @__gather64_i32(<16 x i64> %ptrs, 
                                  <16 x i32> %vecmask) nounwind readonly alwaysinline {
  extract_4s(i64, ptrs)
  extract_4s(i32, vecmask)

  %v1 = call <4 x i32> @llvm.x86.avx2.gather.q.d.256(<4 x i32> poison, i8 * null,
                      <4 x i64> %ptrs_1, <4 x i32> %vecmask_1, i8 1)
  %v2 = call <4 x i32> @llvm.x86.avx2.gather.q.d.256(<4 x i32> poison, i8 * null,
                      <4 x i64> %ptrs_2, <4 x i32> %vecmask_2, i8 1)
  %v3 = call <4 x i32> @llvm.x86.avx2.gather.q.d.256(<4 x i32> poison, i8 * null,
                      <4 x i64> %ptrs_3, <4 x i32> %vecmask_3, i8 1)
  %v4 = call <4 x i32> @llvm.x86.avx2.gather.q.d.256(<4 x i32> poison, i8 * null,
                      <4 x i64> %ptrs_4, <4 x i32> %vecmask_4, i8 1)

  assemble_4s(i32, v, v1, v2, v3, v4)

  ret <16 x i32> %v
}


;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; float gathers

declare <8 x float> @llvm.x86.avx2.gather.d.ps.256(<8 x float> %target, i8 * %ptr,
                       <8 x i32> %indices, <8 x float> %mask, i8 %scale8) readonly nounwind
declare <4 x float> @llvm.x86.avx2.gather.q.ps.256(<4 x float> %target, i8 * %ptr,
                       <4 x i64> %indices, <4 x float> %mask, i8 %scale8) readonly nounwind

define <16 x float> @__gather_base_offsets32_float(i8 * %ptr,
                                  i32 %scale, <16 x i32> %offsets,
                                  <16 x i32> %vecmask) nounwind readonly alwaysinline {
  %mask = bitcast <16 x i32> %vecmask to <16 x float>
  extract_8s(i32, offsets)
  extract_8s(float, mask)

  convert_scale_to_const(v1, llvm.x86.avx2.gather.d.ps.256, 8, float, ptr, offsets_1, i32, mask_1, float, scale, i8)
  convert_scale_to_const(v2, llvm.x86.avx2.gather.d.ps.256, 8, float, ptr, offsets_2, i32, mask_2, float, scale, i8)

  assemble_8s(float, v, v1, v2)

  ret <16 x float> %v
}


define <16 x float> @__gather_base_offsets64_float(i8 * %ptr,
                                   i32 %scale, <16 x i64> %offsets,
                                   <16 x i32> %vecmask) nounwind readonly alwaysinline {
  %mask = bitcast <16 x i32> %vecmask to <16 x float>
  extract_4s(i64, offsets)
  extract_4s(float, mask)

  convert_scale_to_const(v1, llvm.x86.avx2.gather.q.ps.256, 4, float, ptr, offsets_1, i64, mask_1, float, scale, i8)
  convert_scale_to_const(v2, llvm.x86.avx2.gather.q.ps.256, 4, float, ptr, offsets_2, i64, mask_2, float, scale, i8)
  convert_scale_to_const(v3, llvm.x86.avx2.gather.q.ps.256, 4, float, ptr, offsets_3, i64, mask_3, float, scale, i8)
  convert_scale_to_const(v4, llvm.x86.avx2.gather.q.ps.256, 4, float, ptr, offsets_4, i64, mask_4, float, scale, i8)

  assemble_4s(float, v, v1, v2, v3, v4)

  ret <16 x float> %v
}


define <16 x float> @__gather32_float(<16 x i32> %ptrs, 
                                      <16 x i32> %vecmask) nounwind readonly alwaysinline {
  %mask = bitcast <16 x i32> %vecmask to <16 x float>
  extract_8s(float, mask)
  extract_8s(i32, ptrs)

  %v1 = call <8 x float> @llvm.x86.avx2.gather.d.ps.256(<8 x float> poison, i8 * null,
                     <8 x i32> %ptrs_1, <8 x float> %mask_1, i8 1)
  %v2 = call <8 x float> @llvm.x86.avx2.gather.d.ps.256(<8 x float> poison, i8 * null,
                     <8 x i32> %ptrs_2, <8 x float> %mask_2, i8 1)

  assemble_8s(float, v, v1, v2)

  ret <16 x float> %v
}


define <16 x float> @__gather64_float(<16 x i64> %ptrs, 
                                      <16 x i32> %vecmask) nounwind readonly alwaysinline {
  %mask = bitcast <16 x i32> %vecmask to <16 x float>
  extract_4s(i64, ptrs)
  extract_4s(float, mask)

  %v1 = call <4 x float> @llvm.x86.avx2.gather.q.ps.256(<4 x float> poison, i8 * null,
                      <4 x i64> %ptrs_1, <4 x float> %mask_1, i8 1)
  %v2 = call <4 x float> @llvm.x86.avx2.gather.q.ps.256(<4 x float> poison, i8 * null,
                      <4 x i64> %ptrs_2, <4 x float> %mask_2, i8 1)
  %v3 = call <4 x float> @llvm.x86.avx2.gather.q.ps.256(<4 x float> poison, i8 * null,
                      <4 x i64> %ptrs_3, <4 x float> %mask_3, i8 1)
  %v4 = call <4 x float> @llvm.x86.avx2.gather.q.ps.256(<4 x float> poison, i8 * null,
                      <4 x i64> %ptrs_4, <4 x float> %mask_4, i8 1)

  assemble_4s(float, v, v1, v2, v3, v4)

  ret <16 x float> %v
}

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; int64 gathers

declare <4 x i64> @llvm.x86.avx2.gather.d.q.256(<4 x i64> %target, i8 * %ptr,
                       <4 x i32> %indices, <4 x i64> %mask, i8 %scale) readonly nounwind
declare <4 x i64> @llvm.x86.avx2.gather.q.q.256(<4 x i64> %target, i8 * %ptr,
                       <4 x i64> %indices, <4 x i64> %mask, i8 %scale) readonly nounwind

define <16 x i64> @__gather_base_offsets32_i64(i8 * %ptr,
                             i32 %scale, <16 x i32> %offsets,
                             <16 x i32> %mask32) nounwind readonly alwaysinline {
  %vecmask = sext <16 x i32> %mask32 to <16 x i64>
  extract_4s(i32, offsets)
  extract_4s(i64, vecmask)

  convert_scale_to_const(v1, llvm.x86.avx2.gather.d.q.256, 4, i64, ptr, offsets_1, i32, vecmask_1, i64, scale, i8)
  convert_scale_to_const(v2, llvm.x86.avx2.gather.d.q.256, 4, i64, ptr, offsets_2, i32, vecmask_2, i64, scale, i8)
  convert_scale_to_const(v3, llvm.x86.avx2.gather.d.q.256, 4, i64, ptr, offsets_3, i32, vecmask_3, i64, scale, i8)
  convert_scale_to_const(v4, llvm.x86.avx2.gather.d.q.256, 4, i64, ptr, offsets_4, i32, vecmask_4, i64, scale, i8)

  assemble_4s(i64, v, v1, v2, v3, v4)

  ret <16 x i64> %v
}


define <16 x i64> @__gather_base_offsets64_i64(i8 * %ptr,
                             i32 %scale, <16 x i64> %offsets,
                             <16 x i32> %mask32) nounwind readonly alwaysinline {
  %vecmask = sext <16 x i32> %mask32 to <16 x i64>
  extract_4s(i64, offsets)
  extract_4s(i64, vecmask)

  convert_scale_to_const(v1, llvm.x86.avx2.gather.q.q.256, 4, i64, ptr, offsets_1, i64, vecmask_1, i64, scale, i8)
  convert_scale_to_const(v2, llvm.x86.avx2.gather.q.q.256, 4, i64, ptr, offsets_2, i64, vecmask_2, i64, scale, i8)
  convert_scale_to_const(v3, llvm.x86.avx2.gather.q.q.256, 4, i64, ptr, offsets_3, i64, vecmask_3, i64, scale, i8)
  convert_scale_to_const(v4, llvm.x86.avx2.gather.q.q.256, 4, i64, ptr, offsets_4, i64, vecmask_4, i64, scale, i8)

  assemble_4s(i64, v, v1, v2, v3, v4)

  ret <16 x i64> %v
}


define <16 x i64> @__gather32_i64(<16 x i32> %ptrs, 
                                  <16 x i32> %mask32) nounwind readonly alwaysinline {
  %vecmask = sext <16 x i32> %mask32 to <16 x i64>
  extract_4s(i32, ptrs)
  extract_4s(i64, vecmask)

  %v1 = call <4 x i64> @llvm.x86.avx2.gather.d.q.256(<4 x i64> poison, i8 * null,
                      <4 x i32> %ptrs_1, <4 x i64> %vecmask_1, i8 1)
  %v2 = call <4 x i64> @llvm.x86.avx2.gather.d.q.256(<4 x i64> poison, i8 * null,
                      <4 x i32> %ptrs_2, <4 x i64> %vecmask_2, i8 1)
  %v3 = call <4 x i64> @llvm.x86.avx2.gather.d.q.256(<4 x i64> poison, i8 * null,
                      <4 x i32> %ptrs_3, <4 x i64> %vecmask_3, i8 1)
  %v4 = call <4 x i64> @llvm.x86.avx2.gather.d.q.256(<4 x i64> poison, i8 * null,
                      <4 x i32> %ptrs_4, <4 x i64> %vecmask_4, i8 1)

  assemble_4s(i64, v, v1, v2, v3, v4)

  ret <16 x i64> %v
}

define <16 x i64> @__gather64_i64(<16 x i64> %ptrs, 
                                  <16 x i32> %mask32) nounwind readonly alwaysinline {
  %vecmask = sext <16 x i32> %mask32 to <16 x i64>
  extract_4s(i64, ptrs)
  extract_4s(i64, vecmask)

  %v1 = call <4 x i64> @llvm.x86.avx2.gather.q.q.256(<4 x i64> poison, i8 * null,
                      <4 x i64> %ptrs_1, <4 x i64> %vecmask_1, i8 1)
  %v2 = call <4 x i64> @llvm.x86.avx2.gather.q.q.256(<4 x i64> poison, i8 * null,
                      <4 x i64> %ptrs_2, <4 x i64> %vecmask_2, i8 1)
  %v3 = call <4 x i64> @llvm.x86.avx2.gather.q.q.256(<4 x i64> poison, i8 * null,
                      <4 x i64> %ptrs_3, <4 x i64> %vecmask_3, i8 1)
  %v4 = call <4 x i64> @llvm.x86.avx2.gather.q.q.256(<4 x i64> poison, i8 * null,
                      <4 x i64> %ptrs_4, <4 x i64> %vecmask_4, i8 1)

  assemble_4s(i64, v, v1, v2, v3, v4)

  ret <16 x i64> %v
}

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; double gathers

declare <4 x double> @llvm.x86.avx2.gather.q.pd.256(<4 x double> %target, i8 * %ptr,
                       <4 x i64> %indices, <4 x double> %mask, i8 %scale) readonly nounwind
declare <4 x double> @llvm.x86.avx2.gather.d.pd.256(<4 x double> %target, i8 * %ptr,
                       <4 x i32> %indices, <4 x double> %mask, i8 %scale) readonly nounwind

define <16 x double> @__gather_base_offsets32_double(i8 * %ptr,
                             i32 %scale, <16 x i32> %offsets,
                             <16 x i32> %mask32) nounwind readonly alwaysinline {
  %scale8 = trunc i32 %scale to i8
  %vecmask64 = sext <16 x i32> %mask32 to <16 x i64>
  %vecmask = bitcast <16 x i64> %vecmask64 to <16 x double>
  extract_4s(i32, offsets)
  extract_4s(double, vecmask)

  convert_scale_to_const(v1, llvm.x86.avx2.gather.d.pd.256, 4, double, ptr, offsets_1, i32, vecmask_1, double, scale, i8)
  convert_scale_to_const(v2, llvm.x86.avx2.gather.d.pd.256, 4, double, ptr, offsets_2, i32, vecmask_2, double, scale, i8)
  convert_scale_to_const(v3, llvm.x86.avx2.gather.d.pd.256, 4, double, ptr, offsets_3, i32, vecmask_3, double, scale, i8)
  convert_scale_to_const(v4, llvm.x86.avx2.gather.d.pd.256, 4, double, ptr, offsets_4, i32, vecmask_4, double, scale, i8)

  assemble_4s(double, v, v1, v2, v3, v4)

  ret <16 x double> %v
}


define <16 x double> @__gather_base_offsets64_double(i8 * %ptr,
                             i32 %scale, <16 x i64> %offsets,
                             <16 x i32> %mask32) nounwind readonly alwaysinline {
  %vecmask64 = sext <16 x i32> %mask32 to <16 x i64>
  %vecmask = bitcast <16 x i64> %vecmask64 to <16 x double>
  extract_4s(i64, offsets)
  extract_4s(double, vecmask)

  convert_scale_to_const(v1, llvm.x86.avx2.gather.q.pd.256, 4, double, ptr, offsets_1, i64, vecmask_1, double, scale, i8)
  convert_scale_to_const(v2, llvm.x86.avx2.gather.q.pd.256, 4, double, ptr, offsets_2, i64, vecmask_2, double, scale, i8)
  convert_scale_to_const(v3, llvm.x86.avx2.gather.q.pd.256, 4, double, ptr, offsets_3, i64, vecmask_3, double, scale, i8)
  convert_scale_to_const(v4, llvm.x86.avx2.gather.q.pd.256, 4, double, ptr, offsets_4, i64, vecmask_4, double, scale, i8)

  assemble_4s(double, v, v1, v2, v3, v4)

  ret <16 x double> %v
}


define <16 x double> @__gather32_double(<16 x i32> %ptrs, 
                                        <16 x i32> %mask32) nounwind readonly alwaysinline {
  %vecmask64 = sext <16 x i32> %mask32 to <16 x i64>
  %vecmask = bitcast <16 x i64> %vecmask64 to <16 x double>
  extract_4s(i32, ptrs)
  extract_4s(double, vecmask)

  %v1 = call <4 x double> @llvm.x86.avx2.gather.d.pd.256(<4 x double> poison, i8 * null,
                      <4 x i32> %ptrs_1, <4 x double> %vecmask_1, i8 1)
  %v2 = call <4 x double> @llvm.x86.avx2.gather.d.pd.256(<4 x double> poison, i8 * null,
                      <4 x i32> %ptrs_2, <4 x double> %vecmask_2, i8 1)
  %v3 = call <4 x double> @llvm.x86.avx2.gather.d.pd.256(<4 x double> poison, i8 * null,
                      <4 x i32> %ptrs_3, <4 x double> %vecmask_3, i8 1)
  %v4 = call <4 x double> @llvm.x86.avx2.gather.d.pd.256(<4 x double> poison, i8 * null,
                      <4 x i32> %ptrs_4, <4 x double> %vecmask_4, i8 1)

  assemble_4s(double, v, v1, v2, v3, v4)

  ret <16 x double> %v
}


define <16 x double> @__gather64_double(<16 x i64> %ptrs, 
                                        <16 x i32> %mask32) nounwind readonly alwaysinline {
  %vecmask64 = sext <16 x i32> %mask32 to <16 x i64>
  %vecmask = bitcast <16 x i64> %vecmask64 to <16 x double>
  extract_4s(i64, ptrs)
  extract_4s(double, vecmask)

  %v1 = call <4 x double> @llvm.x86.avx2.gather.q.pd.256(<4 x double> poison, i8 * null,
                      <4 x i64> %ptrs_1, <4 x double> %vecmask_1, i8 1)
  %v2 = call <4 x double> @llvm.x86.avx2.gather.q.pd.256(<4 x double> poison, i8 * null,
                      <4 x i64> %ptrs_2, <4 x double> %vecmask_2, i8 1)
  %v3 = call <4 x double> @llvm.x86.avx2.gather.q.pd.256(<4 x double> poison, i8 * null,
                      <4 x i64> %ptrs_3, <4 x double> %vecmask_3, i8 1)
  %v4 = call <4 x double> @llvm.x86.avx2.gather.q.pd.256(<4 x double> poison, i8 * null,
                      <4 x i64> %ptrs_4, <4 x double> %vecmask_4, i8 1)

  assemble_4s(double, v, v1, v2, v3, v4)

  ret <16 x double> %v
}

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; dot product

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; popcnt

declare i32 @llvm.ctpop.i32(i32) nounwind readnone
declare <32 x i8> @llvm.x86.avx2.pshuf.b(<32 x i8>, <32 x i8>) nounwind readnone

;; Use VPSHUFB to look up the bit count of each nibble (four bits).
;; Add the two counts per byte, then sum four byte counts per i32.
;; Mula, Kurz, and Lemire, Fig. 10 (https://arxiv.org/html/1611.07612v9#S3.F10).
define internal <8 x i32> @__popcnt_int32_v8(<8 x i32> %v) nounwind readnone alwaysinline {
  %v_bytes = bitcast <8 x i32> %v to <32 x i8>
  %lo = and <32 x i8> %v_bytes, splat (i8 15)
  %v_shr4 = lshr <8 x i32> %v, splat (i32 4)
  %v_shr4_bytes = bitcast <8 x i32> %v_shr4 to <32 x i8>
  %hi = and <32 x i8> %v_shr4_bytes, splat (i8 15)
  %cnt_lo = call <32 x i8> @llvm.x86.avx2.pshuf.b(
      <32 x i8> <i8 0, i8 1, i8 1, i8 2, i8 1, i8 2, i8 2, i8 3,
                 i8 1, i8 2, i8 2, i8 3, i8 2, i8 3, i8 3, i8 4,
                 i8 0, i8 1, i8 1, i8 2, i8 1, i8 2, i8 2, i8 3,
                 i8 1, i8 2, i8 2, i8 3, i8 2, i8 3, i8 3, i8 4>,
      <32 x i8> %lo)
  %cnt_hi = call <32 x i8> @llvm.x86.avx2.pshuf.b(
      <32 x i8> <i8 0, i8 1, i8 1, i8 2, i8 1, i8 2, i8 2, i8 3,
                 i8 1, i8 2, i8 2, i8 3, i8 2, i8 3, i8 3, i8 4,
                 i8 0, i8 1, i8 1, i8 2, i8 1, i8 2, i8 2, i8 3,
                 i8 1, i8 2, i8 2, i8 3, i8 2, i8 3, i8 3, i8 4>,
      <32 x i8> %hi)
  %byte_sum = add <32 x i8> %cnt_lo, %cnt_hi
  %b32 = bitcast <32 x i8> %byte_sum to <8 x i32>
  %s8 = lshr <8 x i32> %b32, splat (i32 8)
  %a1 = add <8 x i32> %b32, %s8
  %s16 = lshr <8 x i32> %a1, splat (i32 16)
  %a2 = add <8 x i32> %a1, %s16
  %res = and <8 x i32> %a2, splat (i32 63)
  ret <8 x i32> %res
}

;; Count two groups of eight with the VPSHUFB helper above. If the compiler
;; knows the mask is partial, use scalar popcount so it can skip inactive lanes.
define <16 x i32> @__popcnt_int32_varying(<16 x i32> %v, <16 x i32> %mask) nounwind readnone alwaysinline {
entry:
  %mask_known = call i1 @__is_compile_time_constant_mask(<16 x i32> %mask)
  br i1 %mask_known, label %known_mask, label %vec_path

known_mask:
  %mask_bits = call i64 @__movmsk(<16 x i32> %mask)
  %allon = icmp eq i64 %mask_bits, 65535
  br i1 %allon, label %vec_path, label %scalar_path

vec_path:
  %v_lo = shufflevector <16 x i32> %v, <16 x i32> poison,
      <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %v_hi = shufflevector <16 x i32> %v, <16 x i32> poison,
      <8 x i32> <i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  %c_lo = call <8 x i32> @__popcnt_int32_v8(<8 x i32> %v_lo)
  %c_hi = call <8 x i32> @__popcnt_int32_v8(<8 x i32> %v_hi)
  %vec_cnt = shufflevector <8 x i32> %c_lo, <8 x i32> %c_hi,
      <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7,
                  i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  %vec_mask_i1 = trunc <16 x i32> %mask to <16 x i1>
  %vec_res = select <16 x i1> %vec_mask_i1, <16 x i32> %vec_cnt, <16 x i32> zeroinitializer
  ret <16 x i32> %vec_res

scalar_path:
  %e0 = extractelement <16 x i32> %v, i32 0
  %c0 = call i32 @llvm.ctpop.i32(i32 %e0)
  %r0 = insertelement <16 x i32> poison, i32 %c0, i32 0
  forloop(lane, 1, 15, `
  %e`'lane = extractelement <16 x i32> %v, i32 lane
  %c`'lane = call i32 @llvm.ctpop.i32(i32 %e`'lane)
  %r`'lane = insertelement <16 x i32> %r`'eval(lane-1), i32 %c`'lane, i32 lane
')
  %scalar_mask_i1 = trunc <16 x i32> %mask to <16 x i1>
  %scalar_res = select <16 x i1> %scalar_mask_i1, <16 x i32> %r15, <16 x i32> zeroinitializer
  ret <16 x i32> %scalar_res
}

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; popcnt

declare i64 @llvm.ctpop.i64(i64) nounwind readnone
declare <16 x i64> @llvm.ctpop.v16i64(<16 x i64>) nounwind readnone
declare <8 x i64> @llvm.ctpop.v8i64(<8 x i64>) nounwind readnone
declare <64 x i8> @llvm.ctpop.v64i8(<64 x i8>) nounwind readnone
declare i64 @llvm.vector.reduce.or.v8i64(<8 x i64>) nounwind readnone
declare <4 x i64> @llvm.x86.avx2.psad.bw(<32 x i8>, <32 x i8>) nounwind readnone

;; Look up 4 + popcount(low) and 4 - popcount(high) for each byte.
;; VPSADBW takes the absolute difference and sums eight bytes per i64.
;; The offsets cancel, so no separate byte addition is needed.
;; Lemire et al., Fig. 2 (https://arxiv.org/html/1709.07821v6#S4.F2).
define internal <4 x i64> @__popcnt_int64_v4_sad(<4 x i64> %v) nounwind readnone alwaysinline {
  %v_bytes = bitcast <4 x i64> %v to <32 x i8>
  %lo = and <32 x i8> %v_bytes, splat (i8 15)
  %v_shr4 = lshr <4 x i64> %v, splat (i64 4)
  %v_shr4_bytes = bitcast <4 x i64> %v_shr4 to <32 x i8>
  %hi = and <32 x i8> %v_shr4_bytes, splat (i8 15)
  %plus_lo = call <32 x i8> @llvm.x86.avx2.pshuf.b(
      <32 x i8> <i8 4, i8 5, i8 5, i8 6, i8 5, i8 6, i8 6, i8 7,
                 i8 5, i8 6, i8 6, i8 7, i8 6, i8 7, i8 7, i8 8,
                 i8 4, i8 5, i8 5, i8 6, i8 5, i8 6, i8 6, i8 7,
                 i8 5, i8 6, i8 6, i8 7, i8 6, i8 7, i8 7, i8 8>,
      <32 x i8> %lo)
  %minus_hi = call <32 x i8> @llvm.x86.avx2.pshuf.b(
      <32 x i8> <i8 4, i8 3, i8 3, i8 2, i8 3, i8 2, i8 2, i8 1,
                 i8 3, i8 2, i8 2, i8 1, i8 2, i8 1, i8 1, i8 0,
                 i8 4, i8 3, i8 3, i8 2, i8 3, i8 2, i8 2, i8 1,
                 i8 3, i8 2, i8 2, i8 1, i8 2, i8 1, i8 1, i8 0>,
      <32 x i8> %hi)
  ; A 64-bit value has at most 64 set bits. The range tells LLVM that.
  %sum = call range(i64 0, 65) <4 x i64> @llvm.x86.avx2.psad.bw(<32 x i8> %plus_lo, <32 x i8> %minus_hi)
  ret <4 x i64> %sum
}

;; For a partial mask known at compile time, use scalar popcount unless at
;; least four lanes are active and all are even or all are odd. In that case,
;; pack that half of the vector before counting. Full and runtime masks use
;; the VPSADBW helper above on all lanes.
define <16 x i32> @__popcnt_int64_varying(<16 x i64> %0, <16 x i32> %mask) nounwind readnone alwaysinline {
  %mask_known = call i1 @__is_compile_time_constant_mask(<16 x i32> %mask)
  br i1 %mask_known, label %known_mask, label %dyn_simd

known_mask:
  %m = call i64 @__movmsk(<16 x i32> %mask)
  %all_on = icmp eq i64 %m, 65535
  br i1 %all_on, label %dyn_simd, label %check_even

check_even:
  %m_cnt = call i64 @llvm.ctpop.i64(i64 %m)
  %m_dense = icmp ugt i64 %m_cnt, 3
  %m_odd_bits = and i64 %m, 43690
  %m_even_only = icmp eq i64 %m_odd_bits, 0
  %use_even = and i1 %m_dense, %m_even_only
  br i1 %use_even, label %even_half, label %check_odd

check_odd:
  %m_even_bits = and i64 %m, 21845
  %m_odd_only = icmp eq i64 %m_even_bits, 0
  %use_odd = and i1 %m_dense, %m_odd_only
  br i1 %use_odd, label %odd_half, label %scalar_partial

; The shuffle order lets LLVM pack even lanes with VPUNPCKLQDQ and odd
; lanes with VPUNPCKHQDQ. Each 64-bit count fits in 32 bits. Use the other
; 32 bits to zero the adjacent lane.
even_half:
  %ev = shufflevector <16 x i64> %0, <16 x i64> poison,
      <8 x i32> <i32 0, i32 4, i32 2, i32 6, i32 8, i32 12, i32 10, i32 14>
  %ev_test_lanes = shufflevector <16 x i32> %mask, <16 x i32> poison,
      <8 x i32> <i32 0, i32 4, i32 2, i32 6, i32 8, i32 12, i32 10, i32 14>
  %ev_test_active = trunc <8 x i32> %ev_test_lanes to <8 x i1>
  %ev_high = and <8 x i64> %ev, splat (i64 -256)
  %ev_live_high = select <8 x i1> %ev_test_active, <8 x i64> %ev_high, <8 x i64> zeroinitializer
  ; Freeze each lane before testing the high bits across the whole vector.
  %ev_defined_high = freeze <8 x i64> %ev_live_high
  %ev_high_dwords = bitcast <8 x i64> %ev_defined_high to <16 x i32>
  %ev_high_known = call i1 @__is_compile_time_constant_varying_int32(<16 x i32> %ev_high_dwords)
  br i1 %ev_high_known, label %even_known, label %even_wide

; Count only the low byte if LLVM can prove the other bits are zero.
even_known:
  %ev_any_high = call i64 @llvm.vector.reduce.or.v8i64(<8 x i64> %ev_defined_high)
  %ev_use_wide = icmp ne i64 %ev_any_high, 0
  br i1 %ev_use_wide, label %even_wide, label %even_byte

even_wide:
  %ev_q0 = shufflevector <8 x i64> %ev, <8 x i64> poison, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  %ev_q1 = shufflevector <8 x i64> %ev, <8 x i64> poison, <4 x i32> <i32 4, i32 5, i32 6, i32 7>
  %ev_c0 = call <4 x i64> @__popcnt_int64_v4_sad(<4 x i64> %ev_q0)
  %ev_c1 = call <4 x i64> @__popcnt_int64_v4_sad(<4 x i64> %ev_q1)
  %ev_cnt = shufflevector <4 x i64> %ev_c0, <4 x i64> %ev_c1,
      <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %ev_ord = shufflevector <8 x i64> %ev_cnt, <8 x i64> poison,
      <8 x i32> <i32 0, i32 2, i32 1, i32 3, i32 4, i32 6, i32 5, i32 7>
  %ev_lanes = shufflevector <16 x i32> %mask, <16 x i32> poison,
      <8 x i32> <i32 0, i32 2, i32 4, i32 6, i32 8, i32 10, i32 12, i32 14>
  %ev_mask_as_i1 = trunc <8 x i32> %ev_lanes to <8 x i1>
  %ev_masked = select <8 x i1> %ev_mask_as_i1, <8 x i64> %ev_ord, <8 x i64> zeroinitializer
  %ev_res = bitcast <8 x i64> %ev_masked to <16 x i32>
  %ev_bounded = and <16 x i32> %ev_res, const_vector(i32, 127)
  ret <16 x i32> %ev_bounded

even_byte:
  %ev_dwords = trunc <16 x i64> %0 to <16 x i32>
  %ev_byte_mask = and <16 x i32> %mask, <i32 1, i32 0, i32 1, i32 0, i32 1, i32 0, i32 1, i32 0,
                                         i32 1, i32 0, i32 1, i32 0, i32 1, i32 0, i32 1, i32 0>
  %ev_byte_active = trunc <16 x i32> %ev_byte_mask to <16 x i1>
  %ev_selected = select <16 x i1> %ev_byte_active, <16 x i32> %ev_dwords, <16 x i32> zeroinitializer
  %ev_low_bytes = and <16 x i32> %ev_selected, const_vector(i32, 255)
  %ev_bytes = bitcast <16 x i32> %ev_low_bytes to <64 x i8>
  %ev_byte_cnt = call <64 x i8> @llvm.ctpop.v64i8(<64 x i8> %ev_bytes)
  %ev_byte_res = bitcast <64 x i8> %ev_byte_cnt to <16 x i32>
  %ev_byte_bounded = and <16 x i32> %ev_byte_res, const_vector(i32, 15)
  ret <16 x i32> %ev_byte_bounded

odd_half:
  %od = shufflevector <16 x i64> %0, <16 x i64> poison,
      <8 x i32> <i32 1, i32 5, i32 3, i32 7, i32 9, i32 13, i32 11, i32 15>
  %od_cnt = call <8 x i64> @llvm.ctpop.v8i64(<8 x i64> %od)
  %od_hi = shl <8 x i64> %od_cnt, splat (i64 32)
  %od_ord = shufflevector <8 x i64> %od_hi, <8 x i64> poison,
      <8 x i32> <i32 0, i32 2, i32 1, i32 3, i32 4, i32 6, i32 5, i32 7>
  %od_lanes = shufflevector <16 x i32> %mask, <16 x i32> poison,
      <8 x i32> <i32 1, i32 3, i32 5, i32 7, i32 9, i32 11, i32 13, i32 15>
  %od_mask_as_i1 = trunc <8 x i32> %od_lanes to <8 x i1>
  %od_masked = select <8 x i1> %od_mask_as_i1, <8 x i64> %od_ord, <8 x i64> zeroinitializer
  %od_res = bitcast <8 x i64> %od_masked to <16 x i32>
  ret <16 x i32> %od_res

dyn_simd:
  %dq_0 = shufflevector <16 x i64> %0, <16 x i64> poison, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  %dq_1 = shufflevector <16 x i64> %0, <16 x i64> poison, <4 x i32> <i32 4, i32 5, i32 6, i32 7>
  %dq_2 = shufflevector <16 x i64> %0, <16 x i64> poison, <4 x i32> <i32 8, i32 9, i32 10, i32 11>
  %dq_3 = shufflevector <16 x i64> %0, <16 x i64> poison, <4 x i32> <i32 12, i32 13, i32 14, i32 15>
  %dc_0 = call <4 x i64> @__popcnt_int64_v4_sad(<4 x i64> %dq_0)
  %dc_1 = call <4 x i64> @__popcnt_int64_v4_sad(<4 x i64> %dq_1)
  %dc_2 = call <4 x i64> @__popcnt_int64_v4_sad(<4 x i64> %dq_2)
  %dc_3 = call <4 x i64> @__popcnt_int64_v4_sad(<4 x i64> %dq_3)
  %dc_lo = shufflevector <4 x i64> %dc_0, <4 x i64> %dc_1,
      <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %dc_hi = shufflevector <4 x i64> %dc_2, <4 x i64> %dc_3,
      <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %dc = shufflevector <8 x i64> %dc_lo, <8 x i64> %dc_hi,
      <16 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7,
                  i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  %dc_trunc = trunc <16 x i64> %dc to <16 x i32>
  %dmask_as_i1 = trunc <16 x i32> %mask to <16 x i1>
  %dmasked = select <16 x i1> %dmask_as_i1, <16 x i32> %dc_trunc, <16 x i32> zeroinitializer
  ret <16 x i32> %dmasked

scalar_partial:
  %e0 = extractelement <16 x i64> %0, i32 0
  %c0 = call i64 @llvm.ctpop.i64(i64 %e0)
  %t0 = trunc i64 %c0 to i32
  %r0 = insertelement <16 x i32> poison, i32 %t0, i32 0
  forloop(lane, 1, 15, `
  %e`'lane = extractelement <16 x i64> %0, i32 lane
  %c`'lane = call i64 @llvm.ctpop.i64(i64 %e`'lane)
  %t`'lane = trunc i64 %c`'lane to i32
  %r`'lane = insertelement <16 x i32> %r`'eval(lane-1), i32 %t`'lane, i32 lane
')
  %pmask_as_i1 = trunc <16 x i32> %mask to <16 x i1>
  %pmasked = select <16 x i1> %pmask_as_i1, <16 x i32> %r15, <16 x i32> zeroinitializer
  ret <16 x i32> %pmasked
}

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; parallel bit deposit/extract

bmi2_pdep_pext()
