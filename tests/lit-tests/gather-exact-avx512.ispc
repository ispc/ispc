// Check both native gather and native scatter against the byte-address oracle.
// RUN: %{ispc} --pic --target=avx512skx-x16 --addressing=32 -O2 --woff -h %t.h %S/address-gaps.inc -o %t.o
// RUN: %{cc} -O2 -x c -c %S/address-gaps.inc -o %t.c.o --include %t.h
// RUN: %{cc} %t.o %t.c.o -o %t.bin
// RUN: %t.bin scaled_int16 scaled_int32 scaled_int64 masked_int16 masked_int32 masked_int64
// RUN: %{ispc} --pic --target=avx512skx-x16 --addressing=64 -O2 --woff %S/address-gaps.inc -o %t.a64.o
// RUN: %{cc} %t.a64.o %t.c.o -o %t.a64.bin
// RUN: %t.a64.bin scaled_int16 scaled_int32 scaled_int64 masked_int16 masked_int32 masked_int64
// REQUIRES: LINUX_HOST && X86_ENABLED && X86_64_HOST && AVX512_HOST
