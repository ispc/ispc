; Two scalars inserted into lanes of an offset vector are compared operand by
; operand to see whether the lanes are equal. Each xor of an xorshift uses its
; input twice, directly and through a shift, so a comparison that revisits
; each pair for each path takes time exponential in the depth. The comparison
; has a budget: two shallow xorshifts of one value are equal, and the gather
; becomes a load; two deep ones count as different once it runs out.
;
; RUN: %{ispc-opt} --target=sse4-i32x4 --passes=improve-memory-ops %s -o - | FileCheck %s
; REQUIRES: X86_ENABLED

declare <4 x i32> @__pseudo_gather_factored_base_offsets32_i32(ptr, <4 x i32>, i32, <4 x i32>, <4 x i32>)

; CHECK-LABEL: define <4 x i32> @equal_inserted_scalars(
; CHECK: load i32
; CHECK-NOT: call
; CHECK: ret
define <4 x i32> @equal_inserted_scalars(ptr %p, i32 %b) {
  %us0 = shl i32 %b, 13
  %ux0 = xor i32 %us0, %b
  %us1 = lshr i32 %ux0, 17
  %ux1 = xor i32 %us1, %ux0
  %us2 = shl i32 %ux1, 5
  %ux2 = xor i32 %us2, %ux1
  %vs0 = shl i32 %b, 13
  %vx0 = xor i32 %vs0, %b
  %vs1 = lshr i32 %vx0, 17
  %vx1 = xor i32 %vs1, %vx0
  %vs2 = shl i32 %vx1, 5
  %vx2 = xor i32 %vs2, %vx1
  %i0 = insertelement <4 x i32> poison, i32 %ux2, i64 0
  %i1 = insertelement <4 x i32> %i0, i32 %vx2, i64 3
  %r = call <4 x i32> @__pseudo_gather_factored_base_offsets32_i32(ptr %p, <4 x i32> %i1, i32 4, <4 x i32> zeroinitializer, <4 x i32> splat (i32 -1))
  ret <4 x i32> %r
}

; CHECK-LABEL: define <4 x i32> @deep_inserted_scalars(
; CHECK: call <4 x i32> @__pseudo_gather_factored_base_offsets32_i32(ptr %p, <4 x i32> %i1,
define <4 x i32> @deep_inserted_scalars(ptr %p, i32 %b) {
  %us0 = shl i32 %b, 13
  %ux0 = xor i32 %us0, %b
  %us1 = lshr i32 %ux0, 17
  %ux1 = xor i32 %us1, %ux0
  %us2 = shl i32 %ux1, 5
  %ux2 = xor i32 %us2, %ux1
  %us3 = shl i32 %ux2, 13
  %ux3 = xor i32 %us3, %ux2
  %us4 = lshr i32 %ux3, 17
  %ux4 = xor i32 %us4, %ux3
  %us5 = shl i32 %ux4, 5
  %ux5 = xor i32 %us5, %ux4
  %us6 = shl i32 %ux5, 13
  %ux6 = xor i32 %us6, %ux5
  %us7 = lshr i32 %ux6, 17
  %ux7 = xor i32 %us7, %ux6
  %us8 = shl i32 %ux7, 5
  %ux8 = xor i32 %us8, %ux7
  %us9 = shl i32 %ux8, 13
  %ux9 = xor i32 %us9, %ux8
  %us10 = lshr i32 %ux9, 17
  %ux10 = xor i32 %us10, %ux9
  %us11 = shl i32 %ux10, 5
  %ux11 = xor i32 %us11, %ux10
  %us12 = shl i32 %ux11, 13
  %ux12 = xor i32 %us12, %ux11
  %us13 = lshr i32 %ux12, 17
  %ux13 = xor i32 %us13, %ux12
  %us14 = shl i32 %ux13, 5
  %ux14 = xor i32 %us14, %ux13
  %us15 = shl i32 %ux14, 13
  %ux15 = xor i32 %us15, %ux14
  %us16 = lshr i32 %ux15, 17
  %ux16 = xor i32 %us16, %ux15
  %us17 = shl i32 %ux16, 5
  %ux17 = xor i32 %us17, %ux16
  %us18 = shl i32 %ux17, 13
  %ux18 = xor i32 %us18, %ux17
  %us19 = lshr i32 %ux18, 17
  %ux19 = xor i32 %us19, %ux18
  %us20 = shl i32 %ux19, 5
  %ux20 = xor i32 %us20, %ux19
  %us21 = shl i32 %ux20, 13
  %ux21 = xor i32 %us21, %ux20
  %us22 = lshr i32 %ux21, 17
  %ux22 = xor i32 %us22, %ux21
  %us23 = shl i32 %ux22, 5
  %ux23 = xor i32 %us23, %ux22
  %us24 = shl i32 %ux23, 13
  %ux24 = xor i32 %us24, %ux23
  %us25 = lshr i32 %ux24, 17
  %ux25 = xor i32 %us25, %ux24
  %us26 = shl i32 %ux25, 5
  %ux26 = xor i32 %us26, %ux25
  %us27 = shl i32 %ux26, 13
  %ux27 = xor i32 %us27, %ux26
  %us28 = lshr i32 %ux27, 17
  %ux28 = xor i32 %us28, %ux27
  %us29 = shl i32 %ux28, 5
  %ux29 = xor i32 %us29, %ux28
  %us30 = shl i32 %ux29, 13
  %ux30 = xor i32 %us30, %ux29
  %us31 = lshr i32 %ux30, 17
  %ux31 = xor i32 %us31, %ux30
  %us32 = shl i32 %ux31, 5
  %ux32 = xor i32 %us32, %ux31
  %us33 = shl i32 %ux32, 13
  %ux33 = xor i32 %us33, %ux32
  %us34 = lshr i32 %ux33, 17
  %ux34 = xor i32 %us34, %ux33
  %us35 = shl i32 %ux34, 5
  %ux35 = xor i32 %us35, %ux34
  %us36 = shl i32 %ux35, 13
  %ux36 = xor i32 %us36, %ux35
  %us37 = lshr i32 %ux36, 17
  %ux37 = xor i32 %us37, %ux36
  %us38 = shl i32 %ux37, 5
  %ux38 = xor i32 %us38, %ux37
  %us39 = shl i32 %ux38, 13
  %ux39 = xor i32 %us39, %ux38
  %vs0 = shl i32 %b, 13
  %vx0 = xor i32 %vs0, %b
  %vs1 = lshr i32 %vx0, 17
  %vx1 = xor i32 %vs1, %vx0
  %vs2 = shl i32 %vx1, 5
  %vx2 = xor i32 %vs2, %vx1
  %vs3 = shl i32 %vx2, 13
  %vx3 = xor i32 %vs3, %vx2
  %vs4 = lshr i32 %vx3, 17
  %vx4 = xor i32 %vs4, %vx3
  %vs5 = shl i32 %vx4, 5
  %vx5 = xor i32 %vs5, %vx4
  %vs6 = shl i32 %vx5, 13
  %vx6 = xor i32 %vs6, %vx5
  %vs7 = lshr i32 %vx6, 17
  %vx7 = xor i32 %vs7, %vx6
  %vs8 = shl i32 %vx7, 5
  %vx8 = xor i32 %vs8, %vx7
  %vs9 = shl i32 %vx8, 13
  %vx9 = xor i32 %vs9, %vx8
  %vs10 = lshr i32 %vx9, 17
  %vx10 = xor i32 %vs10, %vx9
  %vs11 = shl i32 %vx10, 5
  %vx11 = xor i32 %vs11, %vx10
  %vs12 = shl i32 %vx11, 13
  %vx12 = xor i32 %vs12, %vx11
  %vs13 = lshr i32 %vx12, 17
  %vx13 = xor i32 %vs13, %vx12
  %vs14 = shl i32 %vx13, 5
  %vx14 = xor i32 %vs14, %vx13
  %vs15 = shl i32 %vx14, 13
  %vx15 = xor i32 %vs15, %vx14
  %vs16 = lshr i32 %vx15, 17
  %vx16 = xor i32 %vs16, %vx15
  %vs17 = shl i32 %vx16, 5
  %vx17 = xor i32 %vs17, %vx16
  %vs18 = shl i32 %vx17, 13
  %vx18 = xor i32 %vs18, %vx17
  %vs19 = lshr i32 %vx18, 17
  %vx19 = xor i32 %vs19, %vx18
  %vs20 = shl i32 %vx19, 5
  %vx20 = xor i32 %vs20, %vx19
  %vs21 = shl i32 %vx20, 13
  %vx21 = xor i32 %vs21, %vx20
  %vs22 = lshr i32 %vx21, 17
  %vx22 = xor i32 %vs22, %vx21
  %vs23 = shl i32 %vx22, 5
  %vx23 = xor i32 %vs23, %vx22
  %vs24 = shl i32 %vx23, 13
  %vx24 = xor i32 %vs24, %vx23
  %vs25 = lshr i32 %vx24, 17
  %vx25 = xor i32 %vs25, %vx24
  %vs26 = shl i32 %vx25, 5
  %vx26 = xor i32 %vs26, %vx25
  %vs27 = shl i32 %vx26, 13
  %vx27 = xor i32 %vs27, %vx26
  %vs28 = lshr i32 %vx27, 17
  %vx28 = xor i32 %vs28, %vx27
  %vs29 = shl i32 %vx28, 5
  %vx29 = xor i32 %vs29, %vx28
  %vs30 = shl i32 %vx29, 13
  %vx30 = xor i32 %vs30, %vx29
  %vs31 = lshr i32 %vx30, 17
  %vx31 = xor i32 %vs31, %vx30
  %vs32 = shl i32 %vx31, 5
  %vx32 = xor i32 %vs32, %vx31
  %vs33 = shl i32 %vx32, 13
  %vx33 = xor i32 %vs33, %vx32
  %vs34 = lshr i32 %vx33, 17
  %vx34 = xor i32 %vs34, %vx33
  %vs35 = shl i32 %vx34, 5
  %vx35 = xor i32 %vs35, %vx34
  %vs36 = shl i32 %vx35, 13
  %vx36 = xor i32 %vs36, %vx35
  %vs37 = lshr i32 %vx36, 17
  %vx37 = xor i32 %vs37, %vx36
  %vs38 = shl i32 %vx37, 5
  %vx38 = xor i32 %vs38, %vx37
  %vs39 = shl i32 %vx38, 13
  %vx39 = xor i32 %vs39, %vx38
  %i0 = insertelement <4 x i32> poison, i32 %ux39, i64 0
  %i1 = insertelement <4 x i32> %i0, i32 %vx39, i64 3
  %r = call <4 x i32> @__pseudo_gather_factored_base_offsets32_i32(ptr %p, <4 x i32> %i1, i32 4, <4 x i32> zeroinitializer, <4 x i32> splat (i32 -1))
  ret <4 x i32> %r
}
