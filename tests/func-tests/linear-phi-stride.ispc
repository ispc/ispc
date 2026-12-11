#include "test_static.isph"
// A varying index that changes in a loop is linear with stride 1 only if each
// iteration keeps it so: i = (programCount - 1) - i alternates between an
// ascending and a descending index, i + i doubles the stride, and m & (programCount
// - 1) for m = programIndex + k wraps around. Each load must read the elements
// of its own iteration.

noinline int run(uniform int A[], uniform int n) {
    int i = programIndex;
    int j = programIndex;
    int64 m = programIndex;
    int sum = 0;
    for (uniform int k = 0; k < n; ++k) {
        // Weight each iteration so that loads from a wrong iteration change the sum.
        sum += (k + 1) * (A[i] + A[j] + A[m & (programCount - 1)]);
        i = (programCount - 1) - i;
        j = j + j;
        m = m + 1;
    }
    return sum;
}

task void f_v(uniform float RET[]) {
    uniform int A[1024];
    for (uniform int k = 0; k < 1024; ++k)
        A[k] = k;
    RET[programIndex] = run(A, 4);
}

task void result(uniform float RET[]) {
    // Iteration k reads A[i] = i for i = programIndex, (programCount - 1) -
    // programIndex, ..., A[j] = programIndex << k and A[m & (programCount - 1)] =
    // (programIndex + k) & (programCount - 1).
    int sum = 0;
    for (uniform int k = 0; k < 4; ++k) {
        int i = (k % 2 == 0) ? programIndex : (programCount - 1) - programIndex;
        sum += (k + 1) * (i + (programIndex << k) + ((programIndex + k) & (programCount - 1)));
    }
    RET[programIndex] = sum;
}
