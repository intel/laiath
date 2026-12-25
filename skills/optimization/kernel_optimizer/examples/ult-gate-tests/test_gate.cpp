// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// ULT default-gate regression driver. Compile with
//   icx /nologo /EHsc test_gate.cpp /o test_gate.exe
// then run with argv triples of (cand.bin ref.bin EXPECT) per case.
// Link needs LIB=oneAPI-compiler-lib;MSVC-lib\x64;WinKits-ucrt\x64;WinKits-um\x64
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <string>
#include "ult_compare.h"

static bool rd(const char* p, std::vector<char>& b) {
  FILE* f = fopen(p, "rb");
  if (!f) { fprintf(stderr, "cannot open %s\n", p); return false; }
  fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
  b.resize((size_t)n);
  if (n > 0 && fread(b.data(), 1, (size_t)n, f) != (size_t)n) { fclose(f); return false; }
  fclose(f); return true;
}

int main(int argc, char** argv) {
  int fails = 0, ncase = (argc - 1) / 3;
  for (int c = 1; c + 2 < argc; c += 3) {
    std::vector<char> o, r;
    if (!rd(argv[c], o) || !rd(argv[c + 1], r)) return 2;  // cand ref
    double worst = 0.0;
    bool got = ult_compare_outputs(o, r, &worst);
    bool exp = (std::string(argv[c + 2]) == "PASS");
    bool ok = (got == exp);
    printf("case[%2d/%d] %-28s got=%s expect=%s worst=%.6g %s\n",
           c / 3, ncase, argv[c], got ? "PASS" : "FAIL", argv[c + 2], worst,
           ok ? "OK" : "MISMATCH");
    if (!ok) fails++;
  }
  printf("SUMMARY: %d/%d mismatches\n", fails, ncase);
  return fails ? 1 : 0;
}