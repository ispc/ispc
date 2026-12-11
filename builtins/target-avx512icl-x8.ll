;;  Copyright (c) 2024-2026, Intel Corporation
;;
;;  SPDX-License-Identifier: BSD-3-Clause

define(`WIDTH',`8')
define(`MASK',`i1')
define(`ISA',`AVX512SKX')

include(`util.m4')
;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
;; dot product
declare <8 x i32> @llvm.x86.avx512.vpdpbusd.256(<8 x i32>, <8 x i32>, <8 x i32>) nounwind readnone
define <8 x i32> @__dot4add_u8i8packed(<8 x i32> %a, <8 x i32> %b, <8 x i32> %acc) nounwind readnone alwaysinline {
  %ret = call <8 x i32> @llvm.x86.avx512.vpdpbusd.256(<8 x i32> %acc, <8 x i32> %a, <8 x i32> %b)
  ret <8 x i32> %ret
}
declare <8 x i32> @llvm.x86.avx512.vpdpbusds.256(<8 x i32>, <8 x i32>, <8 x i32>) nounwind readnone
define <8 x i32> @__dot4add_u8i8packed_sat(<8 x i32> %a, <8 x i32> %b, <8 x i32> %acc) nounwind readnone alwaysinline {
  %ret = call <8 x i32> @llvm.x86.avx512.vpdpbusds.256(<8 x i32> %acc, <8 x i32> %a, <8 x i32> %b)
  ret <8 x i32> %ret
}

declare <8 x i32> @llvm.x86.avx512.vpdpwssd.256(<8 x i32>, <8 x i32>, <8 x i32>) nounwind readnone
define <8 x i32> @__dot2add_i16i16packed(<8 x i32> %a, <8 x i32> %b, <8 x i32> %acc) nounwind readnone alwaysinline {
  %ret = call <8 x i32> @llvm.x86.avx512.vpdpwssd.256(<8 x i32> %acc, <8 x i32> %a, <8 x i32> %b)
  ret <8 x i32> %ret
}
declare <8 x i32> @llvm.x86.avx512.vpdpwssds.256(<8 x i32>, <8 x i32>, <8 x i32>) nounwind readnone
define <8 x i32> @__dot2add_i16i16packed_sat(<8 x i32> %a, <8 x i32> %b, <8 x i32> %acc) nounwind readnone alwaysinline {
  %ret = call <8 x i32> @llvm.x86.avx512.vpdpwssds.256(<8 x i32> %acc, <8 x i32> %a, <8 x i32> %b)
  ret <8 x i32> %ret
}

declare <WIDTH x i32> @llvm.ctpop.TYPE_SUFFIX(i32)(<WIDTH x i32>) nounwind readnone
declare <WIDTH x i64> @llvm.ctpop.TYPE_SUFFIX(i64)(<WIDTH x i64>) nounwind readnone
declare <4 x i64> @llvm.ctpop.v4i64(<4 x i64>) nounwind readnone
declare i1 @llvm.is.constant.v8i1(<8 x i1>) nounwind readnone

define <WIDTH x i32> @__popcnt_int32_varying(<WIDTH x i32> %0, <WIDTH x MASK> %mask) nounwind readnone alwaysinline {
  %call = call <WIDTH x i32> @llvm.ctpop.TYPE_SUFFIX(i32)(<WIDTH x i32> %0)
  %masked = select <WIDTH x i1> %mask, <WIDTH x i32> %call, <WIDTH x i32> zeroinitializer
  ret <WIDTH x i32> %masked
}

;; Use LLVM's vector popcount to count the bits in eight i64 lanes.
;; With a known full mask, keep the low 32 bits of each count. Otherwise,
;; count two groups of four, interleave their counts, then shuffle them back
;; to input order before zeroing inactive lanes.
define <WIDTH x i32> @__popcnt_int64_varying(<WIDTH x i64> %0, <WIDTH x MASK> %mask) nounwind readnone alwaysinline {
  %is_const = call i1 @llvm.is.constant.v8i1(<8 x i1> %mask)
  %mask_i8 = bitcast <8 x i1> %mask to i8
  %is_all_ones = icmp eq i8 %mask_i8, -1
  %use_trunc = and i1 %is_const, %is_all_ones
  br i1 %use_trunc, label %all_ones, label %masked_pack

all_ones:
  %call = call <WIDTH x i64> @llvm.ctpop.TYPE_SUFFIX(i64)(<WIDTH x i64> %0)
  %trunc = trunc <WIDTH x i64> %call to <WIDTH x i32>
  ret <WIDTH x i32> %trunc

masked_pack:
  %lo = shufflevector <8 x i64> %0, <8 x i64> poison, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  %hi = shufflevector <8 x i64> %0, <8 x i64> poison, <4 x i32> <i32 4, i32 5, i32 6, i32 7>
  %lo_cnt = call <4 x i64> @llvm.ctpop.v4i64(<4 x i64> %lo)
  %hi_cnt = call <4 x i64> @llvm.ctpop.v4i64(<4 x i64> %hi)
  %hi_shl = shl <4 x i64> %hi_cnt, splat (i64 32)
  %merged64 = or <4 x i64> %lo_cnt, %hi_shl
  %merged32 = bitcast <4 x i64> %merged64 to <8 x i32>
  %packed = shufflevector <8 x i32> %merged32, <8 x i32> poison,
      <8 x i32> <i32 0, i32 2, i32 4, i32 6, i32 1, i32 3, i32 5, i32 7>
  %masked = select <WIDTH x i1> %mask, <WIDTH x i32> %packed, <WIDTH x i32> zeroinitializer
  ret <WIDTH x i32> %masked
}