// Regression test for https://github.com/ispc/ispc/issues/3985
// With 32-bit addressing, the GEP of a varying index steps by the largest of
// 8, 4, 2 and 1 bytes that divides the element size S, h, and its index is
// the extension of the index times S / h, computed in 32 bits: a zero
// extension for an unsigned index (nneg if h is 2 or more, as the byte offset
// fits in 32 bits), a sign extension for a signed one. The
// multiply is nuw for an unsigned index (nsw would make products above
// INT32_MAX poison) and nsw for a signed one. With --wrap-signed-int the byte
// offset is computed in 32 bits without a flag and extended as its type says.
// With --addressing=64 the GEP steps by the element and its index is the
// index extended to 64 bits; a 64-bit unsigned index (and the index on a
// 32-bit target, see 3985-4.ispc) wraps, like the pointer.

// RUN: %{ispc} %s --target=avx2-i32x8 --nostdlib --nowrap -O0 --emit-llvm-text -o - | FileCheck %s
// RUN: %{ispc} %s --target=avx2-i32x8 --nostdlib --nowrap -O0 --emit-llvm-text --wrap-signed-int -o - | FileCheck %s --check-prefix=CHECK_WRAP
// RUN: %{ispc} %s --target=avx2-i32x8 --nostdlib --nowrap -O0 --emit-llvm-text --addressing=64 -o - | FileCheck %s --check-prefix=CHECK_A64

// REQUIRES: X86_ENABLED

// CHECK_A64-LABEL: define void @gather_unsigned
// CHECK_A64: [[IDX:%.*]] = zext <8 x i32> %i_load to <8 x i64>
// CHECK_A64: getelementptr [4 x i8], ptr %p_load, <8 x i64> [[IDX]]
// CHECK_A64-LABEL: define void @gather_signed
// CHECK_A64: [[IDX:%.*]] = sext <8 x i32> %i_load to <8 x i64>
// CHECK_A64: getelementptr [4 x i8], ptr %p_load, <8 x i64> [[IDX]]
// CHECK_A64-LABEL: define void @gather_unsigned64
// CHECK_A64: getelementptr [4 x i8], ptr %p_load, <8 x i64> %i_load

// CHECK-LABEL: define void @gather_unsigned
// CHECK: [[IDX:%.*]] = zext nneg <8 x i32> %i_load to <8 x i64>
// CHECK: getelementptr [4 x i8], ptr %p_load, <8 x i64> [[IDX]]
// CHECK_WRAP-LABEL: define void @gather_unsigned
// CHECK_WRAP: [[OFF:%.*]] = mul <8 x i32> %i_load, splat (i32 4)
// CHECK_WRAP: [[IDX:%.*]] = zext <8 x i32> [[OFF]] to <8 x i64>
// CHECK_WRAP: getelementptr i8, ptr %p_load, <8 x i64> [[IDX]]
void gather_unsigned(uniform float p[], uniform unsigned int32 idx[], uniform float r[]) {
    unsigned int32 i = idx[programIndex];
    r[programIndex] = p[i];
}

// A uniform index of a varying pointer: the index is a scalar of the GEP.
// CHECK-LABEL: define void @varying_ptr_uniform_unsigned
// CHECK: [[IDX:%.*]] = zext nneg i32 %{{.*}}_trunc to i64
// CHECK: getelementptr [4 x i8], <8 x ptr> %p_load, i64 [[IDX]]
// CHECK_WRAP-LABEL: define void @varying_ptr_uniform_unsigned
// CHECK_WRAP: [[OFF:%.*]] = mul i32 %{{.*}}, 4
// CHECK_WRAP: [[IDX:%.*]] = zext i32 [[OFF]] to i64
// CHECK_WRAP: getelementptr i8, <8 x ptr> %p_load, i64 [[IDX]]
void varying_ptr_uniform_unsigned(uniform float *varying p, uniform unsigned int32 i, uniform float r[]) {
    r[programIndex] = p[i];
}

// CHECK-LABEL: define void @gather_signed
// CHECK: [[IDX:%.*]] = sext <8 x i32> %i_load to <8 x i64>
// CHECK: getelementptr [4 x i8], ptr %p_load, <8 x i64> [[IDX]]
void gather_signed(uniform float p[], uniform int32 idx[], uniform float r[]) {
    int32 i = idx[programIndex];
    r[programIndex] = p[i];
}

// p - u negates u as a signed value, so its index is sign extended.
// CHECK-LABEL: define void @ptr_minus_unsigned
// CHECK: [[IDX:%.*]] = sext <8 x i32> %negate_trunc to <8 x i64>
// CHECK: getelementptr [4 x i8], <8 x ptr> {{%.*}}, <8 x i64> [[IDX]]
void ptr_minus_unsigned(uniform float p[], uniform unsigned int32 idx[], uniform float r[]) {
    unsigned int32 u = idx[programIndex];
    uniform float *varying q = p + 1000 - u;
    r[programIndex] = *q;
}

// A 64-bit unsigned index is truncated with 32-bit addressing.
// CHECK-LABEL: define void @gather_unsigned64
// CHECK: [[TRUNC:%.*]] = trunc <8 x i64> %i_load to <8 x i32>
// CHECK: [[IDX:%.*]] = zext nneg <8 x i32> [[TRUNC]] to <8 x i64>
// CHECK: getelementptr [4 x i8], ptr %p_load, <8 x i64> [[IDX]]
void gather_unsigned64(uniform float p[], uniform unsigned int64 idx[], uniform float r[]) {
    unsigned int64 i = idx[programIndex];
    r[programIndex] = p[i];
}

// The soa block of an unsigned index must be computed with a logical shift:
// with an arithmetic one, an index of 2^31 or more gives a negative block
// number, and multiplying it with nuw gives poison.
struct Byte {
    uint8 x;
};
// A block of 16 bytes: 8-byte steps, the block number times 2.
// CHECK-LABEL: @"soa_unsigned
// CHECK: [[MAJOR:%.*]] = lshr <8 x i32> {{%.*}}, splat (i32 4)
// CHECK: [[OFF:%.*]] = mul nuw <8 x i32> [[MAJOR]], splat (i32 2)
// CHECK: [[IDX:%.*]] = zext nneg <8 x i32> [[OFF]] to <8 x i64>
// CHECK: getelementptr [8 x i8], ptr {{%.*}}, <8 x i64> [[IDX]]
uint8 soa_unsigned(soa<16> Byte *uniform p, unsigned int32 u) { return p[u].x; }

// CHECK-LABEL: @"soa_signed
// CHECK: [[MAJOR:%.*]] = ashr <8 x i32> {{%.*}}, splat (i32 4)
// CHECK: [[OFF:%.*]] = mul nsw <8 x i32> [[MAJOR]], splat (i32 2)
// CHECK: [[IDX:%.*]] = sext <8 x i32> [[OFF]] to <8 x i64>
// CHECK: getelementptr [8 x i8], ptr {{%.*}}, <8 x i64> [[IDX]]
uint8 soa_signed(soa<16> Byte *uniform p, int32 i) { return p[i].x; }

// A soa<> array indexed by an unsigned index takes the two-index path.
soa<16> Byte g_bytes[64];
// CHECK-LABEL: @soa_array_unsigned
// CHECK: [[MAJOR:%.*]] = lshr <8 x i32> {{%.*}}, splat (i32 4)
// CHECK: [[OFF:%.*]] = mul nuw <8 x i32> [[MAJOR]], splat (i32 2)
// CHECK: [[IDX:%.*]] = zext nneg <8 x i32> [[OFF]] to <8 x i64>
// CHECK: getelementptr [8 x i8], ptr {{%.*}}, <8 x i64> [[IDX]]
uint8 soa_array_unsigned(unsigned int32 u) { return g_bytes[u].x; }
