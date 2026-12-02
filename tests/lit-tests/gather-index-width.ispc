// Pins the index width (dword or qword) of hardware gathers and scatters for
// each index type, in both addressing modes. A varying address is a GEP whose
// index is the sign extension of a 32-bit value, or the zero extension of a
// value that is known to be non-negative, gives dword offsets with the
// element size as the hardware scale, in either addressing mode: the hardware
// extends the offsets before it scales them. A zero extended unsigned 32-bit
// index stays 64-bit: a dword gather would sign extend it. Sums of two
// varying indices stay 64-bit: their 32-bit sum may wrap
// (address-gap-nested-sum.ispc).
// Related issues: #1581 (unsigned index -> qword gather), #1531 (`x & 255`).

// RUN: %{ispc} %s --target=avx2-i32x8 --addressing=32 --nostdlib --nowrap --emit-llvm-text -o - \
// RUN:   | FileCheck %s --check-prefix=A32 -DGD=llvm.x86.avx2.gather.d.ps.256 -DGQ=llvm.x86.avx2.gather.q.ps.256
// RUN: %{ispc} %s --target=avx2-i32x8 --addressing=64 --nostdlib --nowrap --emit-llvm-text -o - \
// RUN:   | FileCheck %s --check-prefix=A64 -DGD=llvm.x86.avx2.gather.d.ps.256 -DGQ=llvm.x86.avx2.gather.q.ps.256
// RUN: %{ispc} %s --target=avx512skx-x16 --addressing=32 --nostdlib --nowrap --emit-llvm-text -o - \
// RUN:   | FileCheck %s --check-prefixes=A32,SKX32 -DGD=llvm.x86.avx512.mask.gather.dps.512 -DGQ=llvm.x86.avx512.mask.gather.qps.512
// RUN: %{ispc} %s --target=avx512skx-x16 --addressing=64 --nostdlib --nowrap --emit-llvm-text -o - \
// RUN:   | FileCheck %s --check-prefixes=A64,SKX64 -DGD=llvm.x86.avx512.mask.gather.dps.512 -DGQ=llvm.x86.avx512.mask.gather.qps.512

// REQUIRES: X86_ENABLED

// AVX2 has no scatter instruction, so scatters are checked on AVX-512 only.
// The SKX prefixes match the scatter intrinsics by their full names:
// llvm.x86.avx512.mask.scatter.dps.512 and llvm.x86.avx512.mask.scatter.qps.512.

#define G(NAME, IT)                                                                                                    \
    void NAME(uniform float *uniform base, uniform IT *uniform idx, uniform float *uniform out) {                     \
        IT i = idx[programIndex];                                                                                      \
        out[programIndex] = base[i];                                                                                   \
    }
#define S(NAME, IT)                                                                                                    \
    void NAME(uniform float *uniform base, uniform IT *uniform idx, uniform float *uniform val) {                     \
        IT i = idx[programIndex];                                                                                      \
        base[i] = val[programIndex];                                                                                   \
    }

// Signed 8- and 16-bit indices: dword in both modes.
// A32-LABEL: @g_s8___
// A32-NOT: call {{.*}}@[[GQ]](
// A32: call {{.*}}@[[GD]](
// A32-NOT: call {{.*}}@[[GQ]](
// A64-LABEL: @g_s8___
// A64-NOT: call {{.*}}@[[GQ]](
// A64: call {{.*}}@[[GD]](
// A64-NOT: call {{.*}}@[[GQ]](
G(g_s8, int8)

// Unsigned 8- and 16-bit indices: a zero extension from fewer than 32 bits is
// non-negative, so they are dword in both modes.
// A32-LABEL: @g_u8___
// A32-NOT: call {{.*}}@[[GQ]](
// A32: call {{.*}}@[[GD]](
// A32-NOT: call {{.*}}@[[GQ]](
// A64-LABEL: @g_u8___
// A64-NOT: call {{.*}}@[[GQ]](
// A64: call {{.*}}@[[GD]](
// A64-NOT: call {{.*}}@[[GQ]](
G(g_u8, uint8)

// A32-LABEL: @g_s16___
// A32-NOT: call {{.*}}@[[GQ]](
// A32: call {{.*}}@[[GD]](
// A32-NOT: call {{.*}}@[[GQ]](
// A64-LABEL: @g_s16___
// A64-NOT: call {{.*}}@[[GQ]](
// A64: call {{.*}}@[[GD]](
// A64-NOT: call {{.*}}@[[GQ]](
G(g_s16, int16)

// A32-LABEL: @g_u16___
// A32-NOT: call {{.*}}@[[GQ]](
// A32: call {{.*}}@[[GD]](
// A32-NOT: call {{.*}}@[[GQ]](
// A64-LABEL: @g_u16___
// A64-NOT: call {{.*}}@[[GQ]](
// A64: call {{.*}}@[[GD]](
// A64-NOT: call {{.*}}@[[GQ]](
G(g_u16, uint16)

// The scale is the hardware immediate; the i32 index is not shifted
// (gather-scale.ispc).
// A32-LABEL: @g_s32___
// A32-NOT: call {{.*}}@[[GQ]](
// A32: call {{.*}}@[[GD]](
// A32-NOT: call {{.*}}@[[GQ]](
// A64-LABEL: @g_s32___
// A64-NOT: call {{.*}}@[[GQ]](
// A64: call {{.*}}@[[GD]](
// A64-NOT: call {{.*}}@[[GQ]](
G(g_s32, int32)

// The zero extended index may be 2^31 or more, which a dword gather would sign
// extend: qword in both modes.
// TODO(#1581): with 32-bit addressing the byte offset is below 2^32, so the
// index is below 2^30; encode that in the IR to select dword indices.
// A32-LABEL: @g_u32___
// A32-NOT: call {{.*}}@[[GD]](
// A32: call {{.*}}@[[GQ]](
// A32-NOT: call {{.*}}@[[GD]](
// A64-LABEL: @g_u32___
// A64-NOT: call {{.*}}@[[GD]](
// A64: call {{.*}}@[[GQ]](
// A64-NOT: call {{.*}}@[[GD]](
G(g_u32, uint32)

// With --addressing=32 the 64-bit index is truncated to 32 bits.
// A32-LABEL: @g_s64___
// A32-NOT: call {{.*}}@[[GQ]](
// A32: call {{.*}}@[[GD]](
// A32-NOT: call {{.*}}@[[GQ]](
// A64-LABEL: @g_s64___
// A64-NOT: call {{.*}}@[[GD]](
// A64: call {{.*}}@[[GQ]](
// A64-NOT: call {{.*}}@[[GD]](
G(g_s64, int64)

// A32-LABEL: @g_u64___
// A32-NOT: call {{.*}}@[[GD]](
// A32: call {{.*}}@[[GQ]](
// A32-NOT: call {{.*}}@[[GD]](
// A64-LABEL: @g_u64___
// A64-NOT: call {{.*}}@[[GD]](
// A64: call {{.*}}@[[GQ]](
// A64-NOT: call {{.*}}@[[GD]](
G(g_u64, uint64)

// The #1531 noise pattern: the mask makes the index a zero extension of its
// low 8 bits, so it is dword in both modes.
// A32-LABEL: @g_and255___
// A32-NOT: call {{.*}}@[[GQ]](
// A32: call {{.*}}@[[GD]](
// A32-NOT: call {{.*}}@[[GQ]](
// A64-LABEL: @g_and255___
// A64-NOT: call {{.*}}@[[GQ]](
// A64: call {{.*}}@[[GD]](
// A64-NOT: call {{.*}}@[[GQ]](
void g_and255(uniform float *uniform base, uniform int *uniform idx, uniform float *uniform out) {
    int i = idx[programIndex] & 255;
    out[programIndex] = base[i];
}

// A varying 3x3 table read with two varying int indices taken from a constant
// cyclic table (the matrix-to-quaternion idiom). The offset of g.c[j][k] is a
// sum of separately sign-extended terms, which stays 64-bit: ImproveMemoryOps
// narrowed it to a 32-bit offset without a proof that the sum fits
// (address-gap-nested-sum.ispc). The lanes of one varying element are part of
// its 32-bit index with 32-bit addressing, so a single index is dword.
// TODO(#3990): prove the bound of the sum to select dword indices.
struct Grid3 {
    float c[3][3];
};
// A32-LABEL: @cyclic_pick___
// A64-LABEL: @cyclic_pick___
// A64-NOT: call {{.*}}@[[GD]](
// A64: call {{.*}}@[[GQ]](
// A64-NOT: call {{.*}}@[[GD]](
void cyclic_pick(uniform float src[], uniform float r[]) {
    Grid3 g;
    for (uniform int a = 0; a < 3; a++)
        for (uniform int b = 0; b < 3; b++)
            g.c[a][b] = src[(a * 3 + b) * programCount + programIndex];
    float tr = g.c[0][0] + g.c[1][1] + g.c[2][2];
    float res = 0;
    if (tr > 0)
        res = 1 / tr;
    int i = 0;
    static const int next[3] = {1, 2, 0};
    int j = next[i];
    int k = next[j];
    float s = g.c[i][i] - g.c[j][j] - g.c[k][k] + 1;
    float qt[4] = {0, 0, 0, 0};
    qt[k] = (g.c[i][k] + g.c[k][i]) * s;
    r[programIndex] = res + qt[0] + qt[1] + qt[2] + qt[3];
}

// Nested varying indexing with loaded indices: the offset is again a sum of
// two sign-extended 32-bit terms, which stays 64-bit. Addressing mode alone
// is not a sum-range proof (address-gap-nested-sum.ispc).
// TODO(#3990): prove the bound of the sum to select dword indices.
struct Row {
    float v[16];
};
// A32-LABEL: @nested___
// A32-NOT: call {{.*}}@[[GD]](
// A32: call {{.*}}@[[GQ]](
// A32-NOT: call {{.*}}@[[GD]](
// A64-LABEL: @nested___
// A64-NOT: call {{.*}}@[[GD]](
// A64: call {{.*}}@[[GQ]](
// A64-NOT: call {{.*}}@[[GD]](
void nested(uniform Row rows[], uniform int idx[], uniform int jdx[], uniform float out[]) {
    out[programIndex] = rows[idx[programIndex]].v[jdx[programIndex]];
}

// An int64 index with a constant outside the 32-bit range. With
// --addressing=32 the offset arithmetic is 32-bit, so the 2^32 is dropped and
// the offsets are 8 * lane; with --addressing=64 they are 2^34 + 8 * lane,
// and the 2^34 of lane 0 goes into the base, so they are dword offsets too.
// TODO(#3990): evaluate vector loads plus a shuffle for this stride-2 read.
// Preserve these offsets and the active-lane footprint. Two unmasked vector
// loads would read extra elements, requiring a readable-range proof that
// this pointer parameter does not provide; otherwise mask the extra elements.
// A32-LABEL: @big_const___
// A32-NOT: call {{.*}}@[[GQ]](
// A32: call {{.*}}@[[GD]](
// A32-NOT: call {{.*}}@[[GQ]](
// A64-LABEL: @big_const___
// A64: getelementptr i8, ptr %p, i64 17179869184
// A64-NOT: call {{.*}}@[[GQ]](
// A64: call {{.*}}@[[GD]](
// A64-NOT: call {{.*}}@[[GQ]](
void big_const(uniform float p[], uniform float r[]) {
    int64 i = programIndex * 2;
    r[programIndex] = p[i + 0x100000000];
}

// Scatters follow the gathers: dword where the gather is dword, qword
// otherwise.
// SKX32-LABEL: @s_s8___
// SKX32-NOT: call {{.*}}@llvm.x86.avx512.mask.scatter.qps.512(
// SKX32: call {{.*}}@llvm.x86.avx512.mask.scatter.dps.512(
// SKX32-NOT: call {{.*}}@llvm.x86.avx512.mask.scatter.qps.512(
// SKX64-LABEL: @s_s8___
// SKX64-NOT: call {{.*}}@llvm.x86.avx512.mask.scatter.qps.512(
// SKX64: call {{.*}}@llvm.x86.avx512.mask.scatter.dps.512(
// SKX64-NOT: call {{.*}}@llvm.x86.avx512.mask.scatter.qps.512(
S(s_s8, int8)

// SKX32-LABEL: @s_u8___
// SKX32-NOT: call {{.*}}@llvm.x86.avx512.mask.scatter.qps.512(
// SKX32: call {{.*}}@llvm.x86.avx512.mask.scatter.dps.512(
// SKX32-NOT: call {{.*}}@llvm.x86.avx512.mask.scatter.qps.512(
// SKX64-LABEL: @s_u8___
// SKX64-NOT: call {{.*}}@llvm.x86.avx512.mask.scatter.qps.512(
// SKX64: call {{.*}}@llvm.x86.avx512.mask.scatter.dps.512(
// SKX64-NOT: call {{.*}}@llvm.x86.avx512.mask.scatter.qps.512(
S(s_u8, uint8)

// SKX32-LABEL: @s_s16___
// SKX32-NOT: call {{.*}}@llvm.x86.avx512.mask.scatter.qps.512(
// SKX32: call {{.*}}@llvm.x86.avx512.mask.scatter.dps.512(
// SKX32-NOT: call {{.*}}@llvm.x86.avx512.mask.scatter.qps.512(
// SKX64-LABEL: @s_s16___
// SKX64-NOT: call {{.*}}@llvm.x86.avx512.mask.scatter.qps.512(
// SKX64: call {{.*}}@llvm.x86.avx512.mask.scatter.dps.512(
// SKX64-NOT: call {{.*}}@llvm.x86.avx512.mask.scatter.qps.512(
S(s_s16, int16)

// SKX32-LABEL: @s_u16___
// SKX32-NOT: call {{.*}}@llvm.x86.avx512.mask.scatter.qps.512(
// SKX32: call {{.*}}@llvm.x86.avx512.mask.scatter.dps.512(
// SKX32-NOT: call {{.*}}@llvm.x86.avx512.mask.scatter.qps.512(
// SKX64-LABEL: @s_u16___
// SKX64-NOT: call {{.*}}@llvm.x86.avx512.mask.scatter.qps.512(
// SKX64: call {{.*}}@llvm.x86.avx512.mask.scatter.dps.512(
// SKX64-NOT: call {{.*}}@llvm.x86.avx512.mask.scatter.qps.512(
S(s_u16, uint16)

// SKX32-LABEL: @s_s32___
// SKX32-NOT: call {{.*}}@llvm.x86.avx512.mask.scatter.qps.512(
// SKX32: call {{.*}}@llvm.x86.avx512.mask.scatter.dps.512(
// SKX32-NOT: call {{.*}}@llvm.x86.avx512.mask.scatter.qps.512(
// SKX64-LABEL: @s_s32___
// SKX64-NOT: call {{.*}}@llvm.x86.avx512.mask.scatter.qps.512(
// SKX64: call {{.*}}@llvm.x86.avx512.mask.scatter.dps.512(
// SKX64-NOT: call {{.*}}@llvm.x86.avx512.mask.scatter.qps.512(
S(s_s32, int32)

// SKX32-LABEL: @s_u32___
// SKX32-NOT: call {{.*}}@llvm.x86.avx512.mask.scatter.dps.512(
// SKX32: call {{.*}}@llvm.x86.avx512.mask.scatter.qps.512(
// SKX32-NOT: call {{.*}}@llvm.x86.avx512.mask.scatter.dps.512(
// SKX64-LABEL: @s_u32___
// SKX64-NOT: call {{.*}}@llvm.x86.avx512.mask.scatter.dps.512(
// SKX64: call {{.*}}@llvm.x86.avx512.mask.scatter.qps.512(
// SKX64-NOT: call {{.*}}@llvm.x86.avx512.mask.scatter.dps.512(
S(s_u32, uint32)

// SKX32-LABEL: @s_s64___
// SKX32-NOT: call {{.*}}@llvm.x86.avx512.mask.scatter.qps.512(
// SKX32: call {{.*}}@llvm.x86.avx512.mask.scatter.dps.512(
// SKX32-NOT: call {{.*}}@llvm.x86.avx512.mask.scatter.qps.512(
// SKX64-LABEL: @s_s64___
// SKX64-NOT: call {{.*}}@llvm.x86.avx512.mask.scatter.dps.512(
// SKX64: call {{.*}}@llvm.x86.avx512.mask.scatter.qps.512(
// SKX64-NOT: call {{.*}}@llvm.x86.avx512.mask.scatter.dps.512(
S(s_s64, int64)

// SKX32-LABEL: @s_u64___
// SKX32-NOT: call {{.*}}@llvm.x86.avx512.mask.scatter.dps.512(
// SKX32: call {{.*}}@llvm.x86.avx512.mask.scatter.qps.512(
// SKX32-NOT: call {{.*}}@llvm.x86.avx512.mask.scatter.dps.512(
// SKX64-LABEL: @s_u64___
// SKX64-NOT: call {{.*}}@llvm.x86.avx512.mask.scatter.dps.512(
// SKX64: call {{.*}}@llvm.x86.avx512.mask.scatter.qps.512(
// SKX64-NOT: call {{.*}}@llvm.x86.avx512.mask.scatter.dps.512(
S(s_u64, uint64)

// The #1531 noise pattern as a scatter.
// SKX32-LABEL: @s_and255___
// SKX32-NOT: call {{.*}}@llvm.x86.avx512.mask.scatter.qps.512(
// SKX32: call {{.*}}@llvm.x86.avx512.mask.scatter.dps.512(
// SKX32-NOT: call {{.*}}@llvm.x86.avx512.mask.scatter.qps.512(
// SKX64-LABEL: @s_and255___
// SKX64-NOT: call {{.*}}@llvm.x86.avx512.mask.scatter.qps.512(
// SKX64: call {{.*}}@llvm.x86.avx512.mask.scatter.dps.512(
// SKX64-NOT: call {{.*}}@llvm.x86.avx512.mask.scatter.qps.512(
void s_and255(uniform float *uniform base, uniform int *uniform idx, uniform float *uniform val) {
    int i = idx[programIndex] & 255;
    base[i] = val[programIndex];
}

// Original reproducer from #1581 (the 16-byte Vecf4 record): dword gathers
// for the uint16 index; the uint32 index is qword as at g_u32.
typedef float<4> Vecf4;

// A32-LABEL: @ShotgunGatherScatterTest32___
// A32-NOT: call {{.*}}@[[GD]](
// A32: call {{.*}}@[[GQ]](
// A32-NOT: call {{.*}}@[[GD]](
// A64-LABEL: @ShotgunGatherScatterTest32___
// A64-NOT: call {{.*}}@[[GD]](
// A64: call {{.*}}@[[GQ]](
// A64-NOT: call {{.*}}@[[GD]](
// SKX32-NOT: call {{.*}}@llvm.x86.avx512.mask.scatter.dps.512(
// SKX32: call {{.*}}@llvm.x86.avx512.mask.scatter.qps.512(
// SKX32-NOT: call {{.*}}@llvm.x86.avx512.mask.scatter.dps.512(
// SKX64-NOT: call {{.*}}@llvm.x86.avx512.mask.scatter.dps.512(
// SKX64: call {{.*}}@llvm.x86.avx512.mask.scatter.qps.512(
// SKX64-NOT: call {{.*}}@llvm.x86.avx512.mask.scatter.dps.512(
unmasked void ShotgunGatherScatterTest32(uniform Vecf4 *uniform points, uniform unsigned int32 *uniform indices,
                                         uniform unsigned int32 count) {
    for (uniform unsigned int32 i = 0; i < count; i += programCount) {
        varying unsigned int32 pointIndex0 = indices[i + programIndex];

        varying Vecf4 p0 = points[pointIndex0];

        points[pointIndex0] = p0;
    }
}

// A32-LABEL: @ShotgunGatherScatterTest16___
// A64-LABEL: @ShotgunGatherScatterTest16___
unmasked void ShotgunGatherScatterTest16(uniform Vecf4 *uniform points, uniform unsigned int16 *uniform indices,
                                         uniform unsigned int32 count) {
    for (uniform unsigned int32 i = 0; i < count; i += programCount) {
        varying unsigned int16 pointIndex0 = indices[i + programIndex];

        varying Vecf4 p0 = points[pointIndex0];

        points[pointIndex0] = p0;
    }
}
