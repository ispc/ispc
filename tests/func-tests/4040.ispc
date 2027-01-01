#include "test_static.isph"

enum E { A, B };

task void f_fi(uniform float result[], uniform float a[], uniform int b[]) {
    varying E *uniform p = (varying E *uniform)(b + 1);
    result[programIndex] = (int)*p;
}

task void result(uniform float result[]) {
    result[programIndex] = 2 * (programIndex + 2);
}
