;;  Copyright (c) 2020-2026, Intel Corporation
;;
;;  SPDX-License-Identifier: BSD-3-Clause

define(`WIDTH',`16')
define(`MASK',`i16')
define(`ISA',`AVX2')

include(`util.m4')

stdlib_core()
scans()
reduce_equal(WIDTH)
halfTypeGenericImplementation()

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; Stub for mask conversion. LLVM's intrinsics want i1 mask, but we use i8

declare i32 @llvm.x86.sse2.pmovmskb.128(<16 x i8>) nounwind readnone

define i16 @__cast_mask_to_i16 (<WIDTH x MASK> %mask) alwaysinline {
  %mask_i8 = trunc <16 x MASK> %mask to <16 x i8>
  %m = call i32 @llvm.x86.sse2.pmovmskb.128(<16 x i8> %mask_i8)
  %m16 = trunc i32 %m to i16
  ret i16 %m16
}

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; reductions

define i64 @__movmsk(<WIDTH x MASK> %mask) nounwind readnone alwaysinline {
  %res32 = call i16 @__cast_mask_to_i16 (<WIDTH x MASK> %mask)
  %res = zext i16 %res32 to i64
  ret i64 %res
}

define i1 @__any(<WIDTH x MASK> %mask) nounwind readnone alwaysinline {
  %intmask = call i16 @__cast_mask_to_i16 (<WIDTH x MASK> %mask)
  %res = icmp ne i16 %intmask, 0
  ret i1 %res
}

define i1 @__all(<WIDTH x MASK> %mask) nounwind readnone alwaysinline {
  %intmask = call i16 @__cast_mask_to_i16 (<WIDTH x MASK> %mask)
  %res = icmp eq i16 %intmask, -1
  ret i1 %res
}

define i1 @__none(<WIDTH x MASK> %mask) nounwind readnone alwaysinline {
  %intmask = call i16 @__cast_mask_to_i16 (<WIDTH x MASK> %mask)
  %res = icmp eq i16 %intmask, 0
  ret i1 %res
}

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; broadcast/rotate/shift/shuffle

define_shuffles()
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

define <16 x float> @__half_to_float_varying(<16 x i16> %v) nounwind readnone {
  v16tov8(i16, %v, %v0, %v1)
  %r0 = call <8 x float> @llvm.x86.vcvtph2ps.256(<8 x i16> %v0)
  %r1 = call <8 x float> @llvm.x86.vcvtph2ps.256(<8 x i16> %v1)
  v8tov16(float, %r0, %r1, %r)
  ret <16 x float> %r
}

define <16 x i16> @__float_to_half_varying(<16 x float> %v) nounwind readnone {
  v16tov8(float, %v, %v0, %v1)
  %r0 = call <8 x i16> @llvm.x86.vcvtps2ph.256(<8 x float> %v0, i32 0)
  %r1 = call <8 x i16> @llvm.x86.vcvtps2ph.256(<8 x float> %v1, i32 0)
  v8tov16(i16, %r0, %r1, %r)
  ret <16 x i16> %r
}


;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; fast math mode
fastMathFTZDAZ_x86()

;; round/floor/ceil

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; round/floor/ceil uniform float

;; TODO implement through native LLVM intrinsics for round/floor/ceil float/double

declare <4 x float> @llvm.x86.sse41.round.ss(<4 x float>, <4 x float>, i32) nounwind readnone

define float @__round_uniform_float(float) nounwind readonly alwaysinline {
  ; roundss, round mode nearest 0b00 | don't signal precision exceptions 0b1000 = 8
  ; the roundss intrinsic is a total mess--docs say:
  ;
  ;  __m128 _mm_round_ss (__m128 a, __m128 b, const int c)
  ;
  ;  b is a 128-bit parameter. The lowest 32 bits are the result of the rounding function
  ;  on b0. The higher order 96 bits are copied directly from input parameter a. The
  ;  return value is described by the following equations:
  ;
  ;  r0 = RND(b0)
  ;  r1 = a1
  ;  r2 = a2
  ;  r3 = a3
  ;
  ;  It doesn't matter what we pass as a, since we only need the r0 value
  ;  here.  So we pass the same register for both.  Further, only the 0th
  ;  element of the b parameter matters
  %xi = insertelement <4 x float> poison, float %0, i32 0
  %xr = call <4 x float> @llvm.x86.sse41.round.ss(<4 x float> %xi, <4 x float> %xi, i32 8)
  %rs = extractelement <4 x float> %xr, i32 0
  ret float %rs
}

define float @__floor_uniform_float(float) nounwind readonly alwaysinline {
  ; see above for round_ss instrinsic discussion...
  %xi = insertelement <4 x float> poison, float %0, i32 0
  ; roundps, round down 0b01 | don't signal precision exceptions 0b1001 = 9
  %xr = call <4 x float> @llvm.x86.sse41.round.ss(<4 x float> %xi, <4 x float> %xi, i32 9)
  %rs = extractelement <4 x float> %xr, i32 0
  ret float %rs
}

define float @__ceil_uniform_float(float) nounwind readonly alwaysinline {
  ; see above for round_ss instrinsic discussion...
  %xi = insertelement <4 x float> poison, float %0, i32 0
  ; roundps, round up 0b10 | don't signal precision exceptions 0b1010 = 10
  %xr = call <4 x float> @llvm.x86.sse41.round.ss(<4 x float> %xi, <4 x float> %xi, i32 10)
  %rs = extractelement <4 x float> %xr, i32 0
  ret float %rs
}

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; round/floor/ceil uniform doubles

declare <2 x double> @llvm.x86.sse41.round.sd(<2 x double>, <2 x double>, i32) nounwind readnone

define double @__round_uniform_double(double) nounwind readonly alwaysinline {
  %xi = insertelement <2 x double> poison, double %0, i32 0
  %xr = call <2 x double> @llvm.x86.sse41.round.sd(<2 x double> %xi, <2 x double> %xi, i32 8)
  %rs = extractelement <2 x double> %xr, i32 0
  ret double %rs
}

define double @__floor_uniform_double(double) nounwind readonly alwaysinline {
  ; see above for round_ss instrinsic discussion...
  %xi = insertelement <2 x double> poison, double %0, i32 0
  ; roundsd, round down 0b01 | don't signal precision exceptions 0b1001 = 9
  %xr = call <2 x double> @llvm.x86.sse41.round.sd(<2 x double> %xi, <2 x double> %xi, i32 9)
  %rs = extractelement <2 x double> %xr, i32 0
  ret double %rs
}

define double @__ceil_uniform_double(double) nounwind readonly alwaysinline {
  ; see above for round_ss instrinsic discussion...
  %xi = insertelement <2 x double> poison, double %0, i32 0
  ; roundsd, round up 0b10 | don't signal precision exceptions 0b1010 = 10
  %xr = call <2 x double> @llvm.x86.sse41.round.sd(<2 x double> %xi, <2 x double> %xi, i32 10)
  %rs = extractelement <2 x double> %xr, i32 0
  ret double %rs
}

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; round/floor/ceil varying float/doubles

declare <8 x float> @llvm.roundeven.v8f32(<8 x float> %p)
declare <8 x float> @llvm.floor.v8f32(<8 x float> %p)
declare <8 x float> @llvm.ceil.v8f32(<8 x float> %p)

define <16 x float> @__round_varying_float(<16 x float> %v) nounwind readonly alwaysinline {
  v16tov8(float, %v, %v0, %v1)
  %r0 = call <8 x float> @llvm.roundeven.v8f32(<8 x float> %v0)
  %r1 = call <8 x float> @llvm.roundeven.v8f32(<8 x float> %v1)
  v8tov16(float, %r0, %r1, %r)
  ret <16 x float> %r
}

define <16 x float> @__floor_varying_float(<16 x float> %v) nounwind readonly alwaysinline {
  v16tov8(float, %v, %v0, %v1)
  %r0 = call <8 x float> @llvm.floor.v8f32(<8 x float> %v0)
  %r1 = call <8 x float> @llvm.floor.v8f32(<8 x float> %v1)
  v8tov16(float, %r0, %r1, %r)
  ret <16 x float> %r
}

define <16 x float> @__ceil_varying_float(<16 x float> %v) nounwind readonly alwaysinline {
  v16tov8(float, %v, %v0, %v1)
  %r0 = call <8 x float> @llvm.ceil.v8f32(<8 x float> %v0)
  %r1 = call <8 x float> @llvm.ceil.v8f32(<8 x float> %v1)
  v8tov16(float, %r0, %r1, %r)
  ret <16 x float> %r
}

declare <4 x double> @llvm.roundeven.v4f64(<4 x double> %p)
declare <4 x double> @llvm.floor.v4f64(<4 x double> %p)
declare <4 x double> @llvm.ceil.v4f64(<4 x double> %p)

define <16 x double> @__round_varying_double(<16 x double> %v) nounwind readonly alwaysinline {
  v16tov4(double, %v, %v0, %v1, %v2, %v3)
  %r0 = call <4 x double> @llvm.roundeven.v4f64(<4 x double> %v0)
  %r1 = call <4 x double> @llvm.roundeven.v4f64(<4 x double> %v1)
  %r2 = call <4 x double> @llvm.roundeven.v4f64(<4 x double> %v2)
  %r3 = call <4 x double> @llvm.roundeven.v4f64(<4 x double> %v3)
  v4tov16(double, %r0, %r1, %r2, %r3, %r)
  ret <16 x double> %r
}

define <16 x double> @__floor_varying_double(<16 x double> %v) nounwind readonly alwaysinline {
  v16tov4(double, %v, %v0, %v1, %v2, %v3)
  %r0 = call <4 x double> @llvm.floor.v4f64(<4 x double> %v0)
  %r1 = call <4 x double> @llvm.floor.v4f64(<4 x double> %v1)
  %r2 = call <4 x double> @llvm.floor.v4f64(<4 x double> %v2)
  %r3 = call <4 x double> @llvm.floor.v4f64(<4 x double> %v3)
  v4tov16(double, %r0, %r1, %r2, %r3, %r)
  ret <16 x double> %r
}

define <16 x double> @__ceil_varying_double(<16 x double> %v) nounwind readonly alwaysinline {
  v16tov4(double, %v, %v0, %v1, %v2, %v3)
  %r0 = call <4 x double> @llvm.ceil.v4f64(<4 x double> %v0)
  %r1 = call <4 x double> @llvm.ceil.v4f64(<4 x double> %v1)
  %r2 = call <4 x double> @llvm.ceil.v4f64(<4 x double> %v2)
  %r3 = call <4 x double> @llvm.ceil.v4f64(<4 x double> %v3)
  v4tov16(double, %r0, %r1, %r2, %r3, %r)
  ret <16 x double> %r
}

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; trunc float/double

truncate()

;; min/max
;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; float min/max

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; min/max

;; TODO: these are from neon-common, need to make all of them standard utils.
;; TODO: remove int64-minmax from utils
;; TODO: ogt vs ugt?
;; TODO: do uint32/int32 versions through comparison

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

define i32 @__min_uniform_int32(i32, i32) nounwind readnone alwaysinline {
  %cmp = icmp slt i32 %0, %1
  %r = select i1 %cmp, i32 %0, i32 %1
  ret i32 %r
}

define i32 @__max_uniform_int32(i32, i32) nounwind readnone alwaysinline {
  %cmp = icmp sgt i32 %0, %1
  %r = select i1 %cmp, i32 %0, i32 %1
  ret i32 %r
}

define i32 @__min_uniform_uint32(i32, i32) nounwind readnone alwaysinline {
  %cmp = icmp ult i32 %0, %1
  %r = select i1 %cmp, i32 %0, i32 %1
  ret i32 %r
}

define i32 @__max_uniform_uint32(i32, i32) nounwind readnone alwaysinline {
  %cmp = icmp ugt i32 %0, %1
  %r = select i1 %cmp, i32 %0, i32 %1
  ret i32 %r
}

define i64 @__min_uniform_int64(i64, i64) nounwind readnone alwaysinline {
  %cmp = icmp slt i64 %0, %1
  %r = select i1 %cmp, i64 %0, i64 %1
  ret i64 %r
}

define i64 @__max_uniform_int64(i64, i64) nounwind readnone alwaysinline {
  %cmp = icmp sgt i64 %0, %1
  %r = select i1 %cmp, i64 %0, i64 %1
  ret i64 %r
}

define i64 @__min_uniform_uint64(i64, i64) nounwind readnone alwaysinline {
  %cmp = icmp ult i64 %0, %1
  %r = select i1 %cmp, i64 %0, i64 %1
  ret i64 %r
}

define i64 @__max_uniform_uint64(i64, i64) nounwind readnone alwaysinline {
  %cmp = icmp ugt i64 %0, %1
  %r = select i1 %cmp, i64 %0, i64 %1
  ret i64 %r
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

;; implementation note: sqrt uses native LLVM intrinsics
;declare <4 x float> @llvm.x86.sse.sqrt.ss(<4 x float>) nounwind readnone
declare float @llvm.sqrt.f32(float %Val)
define float @__sqrt_uniform_float(float) nounwind readonly alwaysinline {
  %ret = call float @llvm.sqrt.f32(float %0)
  ret float %ret
}

declare <16 x float> @llvm.sqrt.v16f32(<16 x float> %Val)
define <16 x float> @__sqrt_varying_float(<16 x float> %v) nounwind readnone alwaysinline {
  %r = call <16 x float> @llvm.sqrt.v16f32(<16 x float> %v)
  ret <16 x float> %r
}

declare double @llvm.sqrt.f64(double %Val)
define double @__sqrt_uniform_double(double) nounwind readonly alwaysinline {
  %ret = call double @llvm.sqrt.f64(double %0)
  ret double %ret
}

declare <16 x double> @llvm.sqrt.v16f64(<16 x double> %Val)
define <16 x double> @__sqrt_varying_double(<16 x double> %v) nounwind readnone alwaysinline {
  %r = call <16 x double> @llvm.sqrt.v16f64(<16 x double> %v)
  ret <16 x double> %r
}

;; TODO: need to use intrinsics and N-R approximation.
define float @__rsqrt_uniform_float(float) nounwind readonly alwaysinline {
  %s = call float @llvm.sqrt.f32(float %0)
  %ret = fdiv float 1., %s
  ret float %ret
}

define <16 x float> @__rsqrt_varying_float(<16 x float> %v) nounwind readnone alwaysinline {
  %r0 = call <16 x float> @llvm.sqrt.v16f32(<16 x float> %v)
  %r = fdiv <16 x float> <float 1., float 1., float 1., float 1., float 1., float 1., float 1., float 1., float 1., float 1., float 1., float 1., float 1., float 1., float 1., float 1.>, %r0
  ret <16 x float> %r
}

;; TODO: need to use intrinsics
define float @__rsqrt_fast_uniform_float(float) nounwind readonly alwaysinline {
  %ret = call float @__rsqrt_uniform_float(float %0)
  ret float %ret
}

define <16 x float> @__rsqrt_fast_varying_float(<16 x float> %v) nounwind readnone alwaysinline {
  %ret = call <16 x float> @__rsqrt_varying_float(<16 x float> %v)
  ret <16 x float> %ret
}

;; TODO: need to use intrinsics and N-R approximation.
define float @__rcp_uniform_float(float) nounwind readonly alwaysinline {
  %ret = fdiv float 1., %0
  ret float %ret
}

define <16 x float> @__rcp_varying_float(<16 x float> %v) nounwind readnone alwaysinline {
  %ret = fdiv <16 x float> <float 1., float 1., float 1., float 1., float 1., float 1., float 1., float 1., float 1., float 1., float 1., float 1., float 1., float 1., float 1., float 1.>,
                            %v
  ret <16 x float> %ret
}

;; TODO: need to use intrinsics
define float @__rcp_fast_uniform_float(float) nounwind readonly alwaysinline {
  %ret = call float @__rcp_uniform_float(float %0)
  ret float %ret
}

define <16 x float> @__rcp_fast_varying_float(<16 x float> %v) nounwind readnone alwaysinline {
  %ret = call <16 x float> @__rcp_varying_float(<16 x float> %v)
  ret <16 x float> %ret
}

;; These builtins divide exactly, so there is no Newton-Raphson factor to clamp. The unclamped builtins used by
;; --math-lib=fast are the same functions.
define float @__rsqrt_unclamped_uniform_float(float) nounwind readonly alwaysinline {
  %ret = call float @__rsqrt_uniform_float(float %0)
  ret float %ret
}

define <16 x float> @__rsqrt_unclamped_varying_float(<16 x float> %v) nounwind readnone alwaysinline {
  %ret = call <16 x float> @__rsqrt_varying_float(<16 x float> %v)
  ret <16 x float> %ret
}

define float @__rcp_unclamped_uniform_float(float) nounwind readonly alwaysinline {
  %ret = call float @__rcp_uniform_float(float %0)
  ret float %ret
}

define <16 x float> @__rcp_unclamped_varying_float(<16 x float> %v) nounwind readnone alwaysinline {
  %ret = call <16 x float> @__rcp_varying_float(<16 x float> %v)
  ret <16 x float> %ret
}

declare i16 @llvm.ctpop.i16(i16) nounwind readnone
declare i64 @llvm.ctpop.i64(i64) nounwind readnone
declare <16 x i64> @llvm.ctpop.v16i64(<16 x i64>) nounwind readnone
declare i1 @llvm.is.constant.v16i16(<16 x i16>) nounwind readnone

define(`popcnt_int64_lane', `
  %pe$1 = extractelement <WIDTH x i64> %v, i32 $1
  %pc$1 = call i64 @llvm.ctpop.i64(i64 %pe$1)
  %pt$1 = trunc i64 %pc$1 to i32
  %pm$1 = extractelement <WIDTH x i1> %m1, i32 $1
  %ps$1 = select i1 %pm$1, i32 %pt$1, i32 0
  %pi$1 = insertelement <WIDTH x i32> $2, i32 %ps$1, i32 $1')

;; Use scalar popcount if the compiler knows that at most eight lanes are active.
;; Otherwise, use LLVM's vector popcount.
define <WIDTH x i32> @__popcnt_int64_varying(<WIDTH x i64> %v, <WIDTH x MASK> %mask) nounwind readnone alwaysinline {
  %m1 = trunc <WIDTH x MASK> %mask to <WIDTH x i1>
  %bits = bitcast <WIDTH x i1> %m1 to i16
  %nact = call i16 @llvm.ctpop.i16(i16 %bits)
  %few = icmp ule i16 %nact, 8
  %isc = call i1 @llvm.is.constant.v16i16(<16 x i16> %mask)
  %use_scalar = and i1 %isc, %few
  %vc = call <WIDTH x i64> @llvm.ctpop.v16i64(<WIDTH x i64> %v)
  %vt = trunc <WIDTH x i64> %vc to <WIDTH x i32>
  %vec = select <WIDTH x i1> %m1, <WIDTH x i32> %vt, <WIDTH x i32> zeroinitializer
  popcnt_int64_lane(0, zeroinitializer)
  forloop(lane, 1, 15, `popcnt_int64_lane(lane, %pi`'eval(lane-1))
')
  %res = select i1 %use_scalar, <WIDTH x i32> %pi15, <WIDTH x i32> %vec
  ret <WIDTH x i32> %res
}

;; bit ops

ctlztz()

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; svml

include(`svml.m4')
svml(ISA)

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; reductions

;; float
;; TODO: __reduce_add_float may use hadd
define internal <16 x float> @__add_varying_float(<16 x float>,
                                                  <16 x float>) nounwind readnone alwaysinline {
  %s = fadd <16 x float> %0, %1
  ret <16 x float> %s
}

define internal float @__add_uniform_float(float, float) nounwind readnone alwaysinline {
  %s = fadd float %0, %1
  ret float %s
}

define float @__reduce_add_float(<16 x float>) nounwind readonly alwaysinline {
  reduce16(float, @__add_varying_float, @__add_uniform_float)
}

define float @__reduce_min_float(<16 x float>) nounwind readnone alwaysinline {
  reduce16(float, @__min_varying_float, @__min_uniform_float)
}

define float @__reduce_max_float(<16 x float>) nounwind readnone alwaysinline {
  reduce16(float, @__max_varying_float, @__max_uniform_float)
}

;; 32 bit min/max
define i32 @__reduce_min_int32(<16 x i32>) nounwind readnone alwaysinline {
  reduce16(i32, @__min_varying_int32, @__min_uniform_int32)
}

define i32 @__reduce_max_int32(<16 x i32>) nounwind readnone alwaysinline {
  reduce16(i32, @__max_varying_int32, @__max_uniform_int32)
}


define i32 @__reduce_min_uint32(<16 x i32>) nounwind readnone alwaysinline {
  reduce16(i32, @__min_varying_uint32, @__min_uniform_uint32)
}

define i32 @__reduce_max_uint32(<16 x i32>) nounwind readnone alwaysinline {
  reduce16(i32, @__max_varying_uint32, @__max_uniform_uint32)
}

;; double

define internal <16 x double> @__add_varying_double(<16 x double>,
                                                   <16 x double>) nounwind readnone alwaysinline {
  %s = fadd <16 x double> %0, %1
  ret <16 x double> %s
}

define internal double @__add_uniform_double(double, double) nounwind readnone alwaysinline {
  %s = fadd double %0, %1
  ret double %s
}

define double @__reduce_add_double(<16 x double>) nounwind readonly alwaysinline {
  reduce16(double, @__add_varying_double, @__add_uniform_double)
}

define double @__reduce_min_double(<16 x double>) nounwind readnone alwaysinline {
  reduce16(double, @__min_varying_double, @__min_uniform_double)
}

define double @__reduce_max_double(<16 x double>) nounwind readnone alwaysinline {
  reduce16(double, @__max_varying_double, @__max_uniform_double)
}

;; int64

define i64 @__reduce_min_int64(<16 x i64>) nounwind readnone alwaysinline {
  reduce16(i64, @__min_varying_int64, @__min_uniform_int64)
}

define i64 @__reduce_max_int64(<16 x i64>) nounwind readnone alwaysinline {
  reduce16(i64, @__max_varying_int64, @__max_uniform_int64)
}

define i64 @__reduce_min_uint64(<16 x i64>) nounwind readnone alwaysinline {
  reduce16(i64, @__min_varying_uint64, @__min_uniform_uint64)
}

define i64 @__reduce_max_uint64(<16 x i64>) nounwind readnone alwaysinline {
  reduce16(i64, @__max_varying_uint64, @__max_uniform_uint64)
}

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; unaligned loads/loads+broadcasts

masked_load(i8,  1)
masked_load(i16, 2)
masked_load(half, 2)
masked_load(i32, 4)
masked_load(float, 4)
masked_load(i64, 8)
masked_load(double, 8)

gen_masked_store(i8)
gen_masked_store(i16)
gen_masked_store(i32)
gen_masked_store(i64)

masked_store_float_double()


define void @__masked_store_blend_i8(<WIDTH x i8>* nocapture, <WIDTH x i8>,
                                     <WIDTH x MASK> %mask) nounwind alwaysinline {
  %mask_as_i1 = trunc <WIDTH x MASK> %mask to <WIDTH x i1>
  %old = load PTR_OP_ARGS(`<WIDTH x i8>')  %0
  %blend = select <WIDTH x i1> %mask_as_i1, <WIDTH x i8> %1, <WIDTH x i8> %old
  store <WIDTH x i8> %blend, <WIDTH x i8>* %0
  ret void
}

define void @__masked_store_blend_i16(<WIDTH x i16>* nocapture, <WIDTH x i16>,
                                     <WIDTH x MASK> %mask) nounwind alwaysinline {
  %mask_as_i1 = trunc <WIDTH x MASK> %mask to <WIDTH x i1>
  %old = load PTR_OP_ARGS(`<WIDTH x i16>')  %0
  %blend = select <WIDTH x i1> %mask_as_i1, <WIDTH x i16> %1, <WIDTH x i16> %old
  store <WIDTH x i16> %blend, <WIDTH x i16>* %0
  ret void
}

define void @__masked_store_blend_i32(<WIDTH x i32>* nocapture, <WIDTH x i32>, 
                                      <WIDTH x MASK> %mask) nounwind alwaysinline {
  %mask_as_i1 = trunc <WIDTH x MASK> %mask to <WIDTH x i1>
  %old = load PTR_OP_ARGS(`<WIDTH x i32>')  %0
  %blend = select <WIDTH x i1> %mask_as_i1, <WIDTH x i32> %1, <WIDTH x i32> %old
  store <WIDTH x i32> %blend, <WIDTH x i32>* %0
  ret void
}

define void @__masked_store_blend_i64(<WIDTH x i64>* nocapture, <WIDTH x i64>,
                                      <WIDTH x MASK> %mask) nounwind
                                      alwaysinline {
  %mask_as_i1 = trunc <WIDTH x MASK> %mask to <WIDTH x i1>
  %old = load PTR_OP_ARGS(`<WIDTH x i64>')  %0
  %blend = select <WIDTH x i1> %mask_as_i1, <WIDTH x i64> %1, <WIDTH x i64> %old
  store <WIDTH x i64> %blend, <WIDTH x i64>* %0
  ret void
}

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
define_scalarized_scatters(i8)
define_scalarized_factored_scatters(i16)
define_scalarized_scatters(i16)
define_scalarized_factored_scatters(half)
define_scalarized_scatters(half)
define_scalarized_factored_scatters(i32)
define_scalarized_scatters(i32)
define_scalarized_factored_scatters(float)
define_scalarized_scatters(float)
define_scalarized_factored_scatters(i64)
define_scalarized_scatters(i64)
define_scalarized_factored_scatters(double)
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


;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; rcp/rsqrt declarations for half


saturation_arithmetic_novec()

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; dot product

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; popcnt

declare i32 @llvm.ctpop.i32(i32) nounwind readnone
declare <64 x i8> @llvm.ctpop.v64i8(<64 x i8>) nounwind readnone
declare <WIDTH x i32> @llvm.ctpop.TYPE_SUFFIX(i32)(<WIDTH x i32>) nounwind readnone

;; Use scalar popcount for a partial mask known at compile time. Otherwise,
;; count the bits in each byte and sum four byte counts per i32.
define <WIDTH x i32> @__popcnt_int32_varying(<WIDTH x i32> %0, <WIDTH x MASK> %mask) nounwind readnone alwaysinline {
  %is_const = call i1 @llvm.is.constant.v16i16(<WIDTH x MASK> %mask)
  %mask_as_i1 = trunc <WIDTH x MASK> %mask to <WIDTH x i1>
  %mask_bits = bitcast <WIDTH x i1> %mask_as_i1 to i16
  %not_all_on = icmp ne i16 %mask_bits, -1
  %use_scalar = and i1 %is_const, %not_all_on
  br i1 %use_scalar, label %scalar, label %vector

scalar:
  %e0 = extractelement <16 x i32> %0, i32 0
  %c0 = call i32 @llvm.ctpop.i32(i32 %e0)
  %r0 = insertelement <16 x i32> poison, i32 %c0, i32 0
  forloop(lane, 1, 15, `
  %e`'lane = extractelement <16 x i32> %0, i32 lane
  %c`'lane = call i32 @llvm.ctpop.i32(i32 %e`'lane)
  %r`'lane = insertelement <16 x i32> %r`'eval(lane-1), i32 %c`'lane, i32 lane
')
  %smasked = select <WIDTH x i1> %mask_as_i1, <WIDTH x i32> %r15, <WIDTH x i32> zeroinitializer
  ret <WIDTH x i32> %smasked

vector:
  %bytes = bitcast <WIDTH x i32> %0 to <64 x i8>
  %bcnt = call <64 x i8> @llvm.ctpop.v64i8(<64 x i8> %bytes)
  %cnt = bitcast <64 x i8> %bcnt to <WIDTH x i32>
  %sh8 = lshr <WIDTH x i32> %cnt, splat (i32 8)
  %sum2 = add <WIDTH x i32> %cnt, %sh8
  %sh16 = lshr <WIDTH x i32> %sum2, splat (i32 16)
  %sum4 = add <WIDTH x i32> %sum2, %sh16
  %count = and <WIDTH x i32> %sum4, const_vector(i32, 255)
  %vmasked = select <WIDTH x i1> %mask_as_i1, <WIDTH x i32> %count, <WIDTH x i32> zeroinitializer
  ret <WIDTH x i32> %vmasked
}

;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; parallel bit deposit/extract

bmi2_pdep_pext()
