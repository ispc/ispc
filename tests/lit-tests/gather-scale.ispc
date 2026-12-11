// Pins how the element size reaches the address of a hardware gather or
// scatter: as the scale immediate of the instruction.
// Related issues: #1256, #1531.
//
// The frontend computes a varying address with a GEP whose element type has
// the size of the hardware scale, the largest of 8, 4, 2 and 1 that divides
// the element size, and whose index is the sign extension of a 32-bit value.
// ImproveMemoryOps reads them back as 32-bit offsets with that scale, without
// a shift of the index; the hardware extends the offsets before it scales
// them. With --addressing=64 the index of a 32-bit int is the same 32-bit
// value. The asm runs are for Linux, which fixes the register of the first
// argument and the symbol names.
//
// The sse4 run (FAC) covers targets without a gather instruction, where the
// scale goes to the factored pseudo call; it checks the record cases below.

// RUN: %{ispc} %s --target=avx2-i32x8 --addressing=32 --nostdlib --nowrap --emit-llvm-text -o - \
// RUN:   | FileCheck %s --check-prefix=IR32
// RUN: %{ispc} %s --target=avx512skx-x16 --addressing=32 --nostdlib --nowrap --emit-llvm-text -o - \
// RUN:   | FileCheck %s --check-prefixes=IR32,IR32SKX
// RUN: %{ispc} %s --target=avx2-i32x8 --addressing=64 --target-os=linux --nostdlib --nowrap --emit-asm -o - \
// RUN:   | FileCheck %s --check-prefix=ASM64
// RUN: %{ispc} %s --target=avx512skx-x16 --addressing=64 --target-os=linux --nostdlib --nowrap --emit-asm -o - \
// RUN:   | FileCheck %s --check-prefixes=ASM64,ASM64SKX
// RUN: %{ispc} %s --target=sse4-i32x4 --addressing=32 --nostdlib --nowrap --emit-llvm-text -o - \
// RUN:   | FileCheck %s --check-prefix=FAC

// REQUIRES: X86_ENABLED && LINUX_ENABLED

// IR32-LABEL: @g_f___
// IR32-NOT: shl {{.*}}<{{[0-9]+}} x i32>
// IR32: call {{.*}}@llvm.x86.{{avx2.gather.d.ps.256|avx512.mask.gather.dps.512}}({{.*}}, {{i8|i32}} 4)
// ASM64-LABEL: {{^}}g_f___
// ASM64: vgatherdps {{.*}}(%rdi,%{{[yz]}}mm{{[0-9]+}},4)
void g_f(uniform float *uniform f, uniform int *uniform i, uniform float *uniform r) { r[programIndex] = f[i[programIndex]]; }

// IR32-LABEL: @g_d___
// IR32-NOT: shl {{.*}}<{{[0-9]+}} x i32>
// IR32: call {{.*}}@llvm.x86.{{avx2.gather.d.pd.256|avx512.mask.gather.dpd.512}}({{.*}}, {{i8|i32}} 8)
// ASM64-LABEL: {{^}}g_d___
// ASM64: vgatherdpd {{.*}}(%rdi,%{{[xy]}}mm{{[0-9]+}},8)
void g_d(uniform double *uniform f, uniform int *uniform i, uniform double *uniform r) {
    r[programIndex] = f[i[programIndex]];
}

// IR32-LABEL: @g_i64___
// IR32-NOT: shl {{.*}}<{{[0-9]+}} x i32>
// IR32: call {{.*}}@llvm.x86.{{avx2.gather.d.q.256|avx512.mask.gather.dpq.512}}({{.*}}, {{i8|i32}} 8)
// ASM64-LABEL: {{^}}g_i64___
// ASM64: vpgatherdq {{.*}}(%rdi,%{{[xy]}}mm{{[0-9]+}},8)
void g_i64(uniform int64 *uniform f, uniform int *uniform i, uniform int64 *uniform r) {
    r[programIndex] = f[i[programIndex]];
}

// AVX2 has no scatter instruction, so the scatter is checked on AVX-512 only.
// IR32-LABEL: @s_f___
// IR32SKX-NOT: shl {{.*}}<16 x i32>
// IR32SKX: call {{.*}}@llvm.x86.avx512.mask.scatter.dps.512({{.*}}, i32 4)
// ASM64-LABEL: {{^}}s_f___
// ASM64SKX: vscatterdps {{.*}}(%rdi,%zmm{{[0-9]+}},4)
void s_f(uniform float *uniform f, uniform int *uniform i, uniform float *uniform r) { f[i[programIndex]] = r[programIndex]; }

// The nested table lookup from #1531 (examples/cpu/noise). The table is not
// static, so its contents are unknown here. Both lookups are dword with
// scale 4.
// IR32-LABEL: @lookup___
// IR32: call {{.*}}@llvm.x86.{{avx2.gather.d.d.256|avx512.mask.gather.dpi.512}}({{.*}}, {{i8|i32}} 4)
// IR32: call {{.*}}@llvm.x86.{{avx2.gather.d.d.256|avx512.mask.gather.dpi.512}}({{.*}}, {{i8|i32}} 4)
// ASM64-LABEL: {{^}}lookup___
// ASM64: vpgatherdd
// ASM64: vpgatherdd
uniform int perm[512];
void lookup(uniform int out[], uniform int xs[], uniform int ys[]) {
    int x = xs[programIndex] & 255, y = ys[programIndex] & 255;
    out[programIndex] = perm[perm[x] + y];
}

// Records whose size is not a power of two. With 32-bit addressing the
// frontend multiplies the index by 5 and steps by 4 bytes: i * 20 is (i * 5)
// with scale 4, and the field offset is added to the base. With 64-bit
// addressing the index steps by the record and the offsets are 64-bit.
struct Rec {
    float x, y[3], z;
};

// IR32-LABEL: @rec_x_store___
// IR32: mul nsw <{{[0-9]+}} x i32> {{%.*}}, splat (i32 5)
// IR32SKX: call void @llvm.x86.avx512.mask.scatter.dps.512({{.*}}, i32 4)
// FAC-LABEL: @rec_x_store___
// FAC: mul nsw <4 x i32> {{%.*}}, splat (i32 5)
void rec_x_store(uniform Rec recs[], int i, float v) { recs[i].x = v; }

// IR32-LABEL: @rec_x_load___
// IR32: mul nsw <{{[0-9]+}} x i32> {{%.*}}, splat (i32 5)
// IR32: call {{.*}}@llvm.x86.{{avx2.gather.d.ps.256|avx512.mask.gather.dps.512}}({{.*}}, {{i8|i32}} 4)
// FAC-LABEL: @rec_x_load___
// FAC: mul nsw <4 x i32> {{%.*}}, splat (i32 5)
void rec_x_load(uniform Rec recs[], int i, uniform float r[]) { r[programIndex] = recs[i].x; }

// i * 20 + 16: the field offset goes into the base; the gather is dword with
// scale 4.
// IR32-LABEL: @rec_z_load___
// IR32: mul nsw <{{[0-9]+}} x i32> {{%.*}}, splat (i32 5)
// IR32: call {{.*}}@llvm.x86.{{avx2.gather.d.ps.256|avx512.mask.gather.dps.512}}({{.*}}, {{i8|i32}} 4)
// FAC-LABEL: @rec_z_load___
// FAC: mul nsw <4 x i32> {{%.*}}, splat (i32 5)
void rec_z_load(uniform Rec recs[], int i, uniform float r[]) { r[programIndex] = recs[i].z; }

// A runtime stride: the index is i * stride, with the element size as the
// scale.
// IR32-LABEL: @strided___
// IR32: call {{.*}}@llvm.x86.{{avx2.gather.d.ps.256|avx512.mask.gather.dps.512}}({{.*}}, {{i8|i32}} 4)
// ASM64-LABEL: {{^}}strided___
// ASM64: vgatherdps {{.*}},4)
void strided(uniform float p[], int i, uniform int stride, uniform float r[]) { r[programIndex] = p[i * stride]; }

// Original reproducer from #1256 (exported, so it has an internal copy too).
// IR32-LABEL: @gather___
// ASM64-LABEL: {{^}}gather___
// IR32-LABEL: @gather(
// IR32-NOT: shl {{.*}}<{{[0-9]+}} x i32>
// IR32: call {{.*}}@llvm.x86.{{avx2.gather.d.ps.256|avx512.mask.gather.dps.512}}({{.*}}, {{i8|i32}} 4)
// ASM64-LABEL: {{^}}gather:
// ASM64: vgatherdps {{.*}}(%rdi,%{{[yz]}}mm{{[0-9]+}},4)
export void gather(float *uniform f, varying int *uniform i, varying float *uniform r) {
  *r = f[*i];
}
