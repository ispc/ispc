// The frontend stores a varying pointer as integers, through the masked
// store of int64, but loads it as a vector of pointers. When the store
// becomes a plain store, it stores the pointers, so that the load of them is
// forwarded: the call through the stored function pointer is a direct call,
// inlined, without the loop over the distinct pointers of the lanes.

// RUN: %{ispc} %s --target=avx2-i32x8 --arch=x86-64 --nostdlib -O2 --emit-llvm-text -o - | FileCheck %s
// RUN: %{ispc} %s --target=avx512skx-x16 --arch=x86-64 --nostdlib -O2 --woff --emit-llvm-text -o - | FileCheck %s --check-prefix=AVX512

// REQUIRES: X86_ENABLED

typedef float (*FuncType)(float);
float twice(float a) { return 2 * a; }
FuncType func;

// CHECK-LABEL: @call_stored___
// CHECK: store <8 x ptr> <ptr @twice___vyf, {{.*}}>, ptr @func
// CHECK-NOT: cttz
// CHECK: fmul <8 x float> %a, splat (float 2.000000e+00)
// CHECK-NOT: cttz
// CHECK: {{^}}}
float call_stored(float a) {
    unmasked { func = twice; }
    return func(a);
}

// A varying pointer that is the same in every lane: its integers are the
// splat of the integer of one pointer, and the store stores the splat of the
// pointer. The load of it is forwarded once decrement() is inlined: the
// accesses of fp->a are a vector load and store, and the store of the uniform
// member fp->b by every lane is a scatter with 32-bit offsets.
struct Foo {
    int a;
    uniform float b;
};

void decrement(varying Foo *varying fp) {
    ++fp;
    fp->a -= 1;
    fp->b = 1;
}

// AVX512-LABEL: @call_splat(
// AVX512-NOT: gather
// AVX512-NOT: scatter
// AVX512: store <16 x i32>
// AVX512-NEXT: call void @llvm.x86.avx512.mask.scatter.dps.512(ptr {{.*}}, <16 x i32> zeroinitializer, <16 x float> splat (float 1.000000e+00), i32 1)
// AVX512-NOT: gather
// AVX512-NOT: scatter
// AVX512: {{^}}}
export void call_splat(uniform float r[], uniform float x[]) {
    Foo f[2] = {{1, 2}, {x[programIndex], 3}};
    decrement(f);
    r[programIndex] = f[1].a;
}
