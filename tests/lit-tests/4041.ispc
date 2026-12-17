// RUN: %{ispc} %s --arch=riscv64 --target-os=linux --target=rvv-x4 --nostdlib --nowrap --emit-llvm-text -o - | FileCheck %s --check-prefixes=DEFAULT,CHECK
// RUN: %{ispc} %s --arch=riscv64 --target-os=linux --target=rvv-x4 --nostdlib --nowrap --opt=force-aligned-memory --emit-llvm-text -o - | FileCheck %s --check-prefixes=ALIGNED,CHECK
// REQUIRES: RISCV_ENABLED && LINUX_ENABLED

// DEFAULT: load <4 x i8>, ptr %p, align 1{{(,|$)}}
// ALIGNED: load <4 x i8>, ptr %p, align 4
varying int8 load_byte(varying int8 *uniform p) { return *p; }

// DEFAULT: load <4 x i8>, ptr %p, align 1{{(,|$)}}
// ALIGNED: load <4 x i8>, ptr %p, align 4
varying bool load_bool(varying bool *uniform p) { return *p; }

// DEFAULT: load <4 x double>, ptr %p, align 8
// ALIGNED: load <4 x double>, ptr %p, align 16
varying double load_double(varying double *uniform p) { return *p; }

// DEFAULT: load <4 x float>, ptr %p, align 4
// ALIGNED: load <4 x float>, ptr %p, align 16
// CHECK: @llvm.masked.store.v4f32.p0({{.*}}ptr {{(align 4 %q|%q, i32 4)}},
void add_one(varying float *uniform p, varying float *uniform q) {
    *q = *p + 1;
}

// CHECK: @llvm.masked.load.v4f32.p0(ptr {{(readonly )?(align 4 %[^,]+|%[^,]+, i32 4)}},
// CHECK: @llvm.masked.store.v4f32.p0({{.*}}ptr {{(align 4 %[^,]+|%[^,]+, i32 4)}},
void scale(uniform float a[], uniform float b[], uniform int n) {
    foreach (i = 0 ... n) b[i] = a[i] * 2;
}
