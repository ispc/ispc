// '#pragma unroll' and '#pragma nounroll' on uniform for and do-while loops
// in a function template are kept in its instantiations. Whether a do-while
// loop is varying, which drops the pragma, is decided for each instantiation.

// RUN: %{ispc} %s --target=host --nowrap -O0 --emit-llvm-text --no-discard-value-names --nostdlib -o - | FileCheck %s
// RUN: %{ispc} %s --target=host --nowrap -O0 --nostdlib -o %t.o 2>&1 | FileCheck %s --check-prefix=WARN
// RUN: %{ispc} %s --target=host --nowrap -O0 --emit-llvm-text --nostdlib -o - | FileCheck %s --check-prefix=NOVARYING

// CHECK-LABEL: define {{.*}}void @for_unroll___
// CHECK: br label %{{[a-zA-Z_][a-zA-Z0-9_.]*}}, !llvm.loop ![[FOR_UNROLL:[0-9]+]]
template <int N> void for_unroll(uniform float a[]) {
#pragma unroll
    for (uniform int i = 0; i < N; ++i)
        a[i] += 1;
}

// CHECK-LABEL: define {{.*}}void @for_unroll_count___
// CHECK: br label %{{[a-zA-Z_][a-zA-Z0-9_.]*}}, !llvm.loop ![[FOR_COUNT:[0-9]+]]
template <typename T> void for_unroll_count(uniform T a[], uniform int n) {
#pragma unroll 4
    for (uniform int i = 0; i < n; ++i)
        a[i] += 1;
}

// CHECK-LABEL: define {{.*}}void @do_nounroll___
// CHECK: br i1 %{{[a-zA-Z_][a-zA-Z0-9_.]*}}, label %{{[a-zA-Z_][a-zA-Z0-9_.]*}}, label %{{[a-zA-Z_][a-zA-Z0-9_.]*}}, !llvm.loop ![[DO_NOUNROLL:[0-9]+]]
template <int N> void do_nounroll(uniform float a[]) {
    uniform int i = 0;
#pragma nounroll
    do {
        a[i] += 1;
        ++i;
    } while (i < N);
}

// The test is varying in the instantiation, so the pragma is dropped. Its
// count is used by no other loop, so it must not appear in the module.
// WARN: template_loop_unroll.ispc:[[@LINE+6]]:5: Warning: '#pragma unroll/nounroll' ignored - not supported for varying do loop.
// WARN-NOT: Warning
// NOVARYING-NOT: !"llvm.loop.unroll.count", i32 7}
template <typename T> void do_varying(uniform float a[], T n) {
    T i = 0;
#pragma unroll 7
    do {
        a[programIndex] += 1;
        ++i;
    } while (i < n);
}

// The test is uniform in the instantiation, so the pragma is kept.
// CHECK-LABEL: define {{.*}}void @do_uniform_bool___
// CHECK: br i1 %{{[a-zA-Z_][a-zA-Z0-9_.]*}}, label %{{[a-zA-Z_][a-zA-Z0-9_.]*}}, label %{{[a-zA-Z_][a-zA-Z0-9_.]*}}, !llvm.loop ![[DO_UNIFORM_BOOL:[0-9]+]]
template <typename T> void do_uniform_bool(uniform float a[], T t) {
    uniform int i = 0;
#pragma unroll 2
    do {
        a[i] += 1;
        ++i;
        t = i < 8;
    } while (t);
}

template void for_unroll<8>(uniform float a[]);
template void for_unroll_count<float>(uniform float a[], uniform int n);
template void do_nounroll<8>(uniform float a[]);
template void do_varying<varying int>(uniform float a[], varying int n);
template void do_uniform_bool<uniform bool>(uniform float a[], uniform bool t);

// CHECK: ![[FOR_UNROLL]] = distinct !{![[FOR_UNROLL]], ![[ENABLE:[0-9]+]]
// CHECK: ![[ENABLE]] = !{!"llvm.loop.unroll.enable"}
// CHECK: ![[FOR_COUNT]] = distinct !{![[FOR_COUNT]], ![[COUNT:[0-9]+]]
// CHECK: ![[COUNT]] = !{!"llvm.loop.unroll.count", i32 4}
// CHECK: ![[DO_NOUNROLL]] = distinct !{![[DO_NOUNROLL]], ![[DISABLE:[0-9]+]]
// CHECK: ![[DISABLE]] = !{!"llvm.loop.unroll.disable"}
// CHECK: ![[DO_UNIFORM_BOOL]] = distinct !{![[DO_UNIFORM_BOOL]], ![[COUNT2:[0-9]+]]
// CHECK: ![[COUNT2]] = !{!"llvm.loop.unroll.count", i32 2}
