#include "test_static.isph"
// A varying index that changes in a loop is linear with stride 1 only if each
// iteration keeps it so: i = (programCount - 1) - i alternates between an
// ascending and a descending index, i + i doubles the stride, m & (programCount
// - 1) for m = programIndex + k wraps around, and l + programIndex grows the
// stride by one, also through a pointer selected by a uniform condition. Each
// load and store must access the elements of its own iteration.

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

noinline int run_plus_lanes(uniform int A[], uniform int n) {
    int l = programIndex;
    int sum = 0;
    for (uniform int k = 0; k < n; ++k) {
        sum += (k + 1) * A[l];
        l += programIndex;
    }
    return sum;
}

noinline int run_selected(uniform int A[], uniform int B[], uniform int n) {
    int l = programIndex;
    int sum = 0;
    for (uniform int k = 0; k < n; ++k) {
        sum += (k + 1) * *(n > 4 ? A + l : B + l);
        l += programIndex;
    }
    return sum;
}

noinline void run_selected_store(uniform int A[], uniform int B[], uniform int n) {
    int l = programIndex;
    for (uniform int k = 0; k < n; ++k) {
        *(n > 4 ? A + l : B + l) = k * programCount + programIndex + 10;
        l += programIndex;
    }
}

task void f_v(uniform float RET[]) {
    uniform int A[1024];
    uniform int S[1024];
    for (uniform int k = 0; k < 1024; ++k) {
        A[k] = k;
        S[k] = 0;
    }
    run_selected_store(A, S, 4);
    // The last iteration stores to S[4 * programIndex].
    RET[programIndex] = run(A, 4) + run_plus_lanes(A, 4) + run_selected(S, A, 4) + S[4 * programIndex];
}

task void result(uniform float RET[]) {
    // Iteration k reads A[i] = i for i = programIndex, (programCount - 1) -
    // programIndex, ..., A[j] = programIndex << k and A[m & (programCount - 1)] =
    // (programIndex + k) & (programCount - 1). run_plus_lanes() reads A[l] = (k +
    // 1) * programIndex, and so does run_selected().
    int sum = 0;
    for (uniform int k = 0; k < 4; ++k) {
        int i = (k % 2 == 0) ? programIndex : (programCount - 1) - programIndex;
        sum += (k + 1) * (i + (programIndex << k) + ((programIndex + k) & (programCount - 1)));
        sum += 2 * (k + 1) * (k + 1) * programIndex;
    }
    RET[programIndex] = sum + 3 * programCount + programIndex + 10;
}
