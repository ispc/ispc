; Bitwise offsets have no nsw/nuw flags to query. Keep the whole offset and
; scale 1 when converting either extension to a factored gather.
;
; Strip dead pre-rewrite offsets so FileCheck ties the live cast to the gather.
; RUN: %{ispc-opt} --target=sse4-i32x4 --addressing=64 --passes=improve-memory-ops %s -o - | opt -passes=dce -S | FileCheck %s
; REQUIRES: X86_ENABLED

declare <4 x i8> @__pseudo_gather64_i8(<4 x i64>, <4 x i32>)
declare <4 x i8> @__pseudo_gather_factored_base_offsets64_i8(ptr, <4 x i64>, i32, <4 x i64>, <4 x i32>)

; CHECK-LABEL: define <4 x i8> @signed_bitwise_offset(
; CHECK: [[MASKED:%.*]] = and <4 x i32> %x, %bits
; CHECK: [[OFF:%.*]] = sext <4 x i32> [[MASKED]] to <4 x i64>
; CHECK: call <4 x i8> @__pseudo_gather_factored_base_offsets64_i8(ptr {{[^,]+}}, <4 x i64> [[OFF]], i32 1, <4 x i64> zeroinitializer, <4 x i32> %mask)
define <4 x i8> @signed_bitwise_offset(ptr %base, <4 x i32> %x, <4 x i32> %bits, <4 x i32> %mask) {
  %b = ptrtoint ptr %base to i64
  %s = insertelement <4 x i64> poison, i64 %b, i32 0
  %bases = shufflevector <4 x i64> %s, <4 x i64> poison, <4 x i32> zeroinitializer
  %masked = and <4 x i32> %x, %bits
  %off = sext <4 x i32> %masked to <4 x i64>
  %addresses = add <4 x i64> %bases, %off
  %v = call <4 x i8> @__pseudo_gather64_i8(<4 x i64> %addresses, <4 x i32> %mask)
  ret <4 x i8> %v
}

; CHECK-LABEL: define <4 x i8> @unsigned_bitwise_offset(
; CHECK: [[MASKED:%.*]] = and <4 x i32> %x, %bits
; CHECK: [[OFF:%.*]] = zext <4 x i32> [[MASKED]] to <4 x i64>
; CHECK: call <4 x i8> @__pseudo_gather_factored_base_offsets64_i8(ptr {{[^,]+}}, <4 x i64> [[OFF]], i32 1, <4 x i64> zeroinitializer, <4 x i32> %mask)
define <4 x i8> @unsigned_bitwise_offset(ptr %base, <4 x i32> %x, <4 x i32> %bits, <4 x i32> %mask) {
  %b = ptrtoint ptr %base to i64
  %s = insertelement <4 x i64> poison, i64 %b, i32 0
  %bases = shufflevector <4 x i64> %s, <4 x i64> poison, <4 x i32> zeroinitializer
  %masked = and <4 x i32> %x, %bits
  %off = zext <4 x i32> %masked to <4 x i64>
  %addresses = add <4 x i64> %bases, %off
  %v = call <4 x i8> @__pseudo_gather64_i8(<4 x i64> %addresses, <4 x i32> %mask)
  ret <4 x i8> %v
}

; With x = 1 << 30, this i32 multiply wraps to INT32_MIN. Moving the
; scale past the sext would instead produce a positive offset.
; CHECK-LABEL: define <4 x i8> @wrapping_scale(
; CHECK: [[PRODUCT:%.*]] = mul <4 x i32> %x,
; CHECK: [[OFF:%.*]] = sext <4 x i32> [[PRODUCT]] to <4 x i64>
; CHECK: call <4 x i8> @__pseudo_gather_factored_base_offsets64_i8(ptr {{[^,]+}}, <4 x i64> [[OFF]], i32 1, <4 x i64> zeroinitializer, <4 x i32> %mask)
define <4 x i8> @wrapping_scale(ptr %base, <4 x i32> %x, <4 x i32> %mask) {
  %b = ptrtoint ptr %base to i64
  %s = insertelement <4 x i64> poison, i64 %b, i32 0
  %bases = shufflevector <4 x i64> %s, <4 x i64> poison, <4 x i32> zeroinitializer
  %product = mul <4 x i32> %x, <i32 2, i32 2, i32 2, i32 2>
  %off = sext <4 x i32> %product to <4 x i64>
  %addresses = add <4 x i64> %bases, %off
  %v = call <4 x i8> @__pseudo_gather64_i8(<4 x i64> %addresses, <4 x i32> %mask)
  ret <4 x i8> %v
}
