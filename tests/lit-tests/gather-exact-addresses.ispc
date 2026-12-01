// Compare the optimized reads and writes with independent byte-address oracles.
// RUN: %{ispc} --pic --target=sse4-i32x4 -O2 --woff -h %t.h %S/address-gaps.inc -o %t.o
// RUN: %{cc} -O2 -x c -c %S/address-gaps.inc -o %t.c.o --include %t.h
// RUN: %{cc} %t.o %t.c.o -o %t.bin
// RUN: %t.bin scaled_int16 scaled_int32 scaled_int64 masked_int16 masked_int32 masked_int64
// RUN: %{ispc} --pic --target=avx2-i32x8 --addressing=32 -O2 --woff -h %t.avx.h %S/address-gaps.inc -o %t.avx.o
// RUN: %{cc} -O2 -x c -c %S/address-gaps.inc -o %t.avx.c.o --include %t.avx.h
// RUN: %{cc} %t.avx.o %t.avx.c.o -o %t.avx.bin
// RUN: %t.avx.bin scaled_int16 scaled_int32 scaled_int64 masked_int16 masked_int32 masked_int64
// RUN: %{ispc} --pic --target=sse4-i32x4 --addressing=64 -O2 --woff %S/address-gaps.inc -o %t.sse64.o
// RUN: %{cc} %t.sse64.o %t.c.o -o %t.sse64.bin
// RUN: %t.sse64.bin scaled_int16 scaled_int32 scaled_int64 masked_int16 masked_int32 masked_int64
// RUN: %{ispc} --pic --target=avx2-i32x8 --addressing=64 -O2 --woff %S/address-gaps.inc -o %t.avx64.o
// RUN: %{cc} %t.avx64.o %t.avx.c.o -o %t.avx64.bin
// RUN: %t.avx64.bin scaled_int16 scaled_int32 scaled_int64 masked_int16 masked_int32 masked_int64
// RUN: %{ispc} --pic --target=generic-i32x4 --addressing=32 -O2 --woff %S/address-gaps.inc -o %t.generic.o
// RUN: %{cc} %t.generic.o %t.c.o -o %t.generic.bin
// RUN: %t.generic.bin scaled_int16 scaled_int32 scaled_int64 masked_int16 masked_int32 masked_int64
// RUN: %{ispc} --pic --target=avx2-i32x8 --addressing=64 --opt=disable-gathers --opt=disable-scatters --wrap-signed-int -O2 --woff -h %t.wrap.h %S/address-gaps.inc -o %t.wrap.o
// RUN: %{cc} -O2 -x c -c %S/address-gaps.inc -o %t.wrap.c.o --include %t.wrap.h
// RUN: %{cc} %t.wrap.o %t.wrap.c.o -o %t.wrap.bin
// RUN: %t.wrap.bin signed_wrap_gather_scatter_i8 signed_wrap_load_i8 wrap_load_i8 wrap_store_i8
// REQUIRES: LINUX_HOST && X86_ENABLED && X86_64_HOST
