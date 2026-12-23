// solve8.h: the solution of an 8 x 8 linear system A x = b in float, by Gaussian elimination
// with partial pivoting on the augmented 8 x 9 matrix [A | b], then back substitution. One
// self-contained header for plain C++, CUDA and Metal (MSL), shared verbatim by HomLib and
// CudaSift, where it solves the 8 x 8 system of the 4-point inhomogeneous DLT (Hartley and
// Zisserman, Multiple View Geometry, 2nd ed., Sec. 4.1.2).
//
// Written independently from the textbook algorithm (G. H. Golub and C. F. Van Loan, Matrix
// Computations, Johns Hopkins: Gaussian elimination with partial pivoting, and row-oriented back
// substitution). The documentation of LAPACK's sgetf2 and sgetrs (https://www.netlib.org/lapack/,
// BSD 3-Clause) was used as a reference for the choice of pivot (the first entry of largest
// magnitude, as the BLAS isamax) and for overwriting b with x; no code is derived from LAPACK.
//
// MIT License
//
// Copyright (c) 2026 Frédéric Devernay
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//
// Macros (each can be defined before this header):
// - S8_FUNC: the function's qualifiers. Default: "static inline" (C++, Metal),
//   "static inline __host__ __device__" (CUDA).
// - S8_THREAD: the address space of the matrix. Default: "thread" (Metal), empty otherwise.
// - S8_NO_UNROLL: 1 for plain loops that index the rows at run time (faster on Apple GPUs),
//   0 for fully unrolled loops whose arrays are indexed by constants only, so they stay in
//   registers (no local memory on CUDA). Default: 1 on Metal, 0 otherwise. Both give the same
//   results, bit for bit: they do the same operations in the same order, and differ only in how
//   the pivot row is swapped (exact either way). Every multiply-add is an explicit fma, so that
//   the compiler's contraction of a*b+c (which differed between the two on clang -O2) can't
//   change the rounding. On x86 without FMA instructions, fmaf is a slow library call.
//
// Numerics: partial pivoting does not depend on the scaling of the columns. Scaling the point
// coordinates of the DLT by a power of two scales the columns of A and b by powers of two, which
// changes neither the pivots chosen nor the rounding of any operation (barring underflow and
// overflow), so the solution is the same, scaled exactly. The reciprocal of each pivot is
// computed once and multiplied by (with fast math, as CudaSift's --use_fast_math, a division is
// approximate anyway).

#ifndef S8_SOLVE8_H_
#define S8_SOLVE8_H_

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#else
#include <math.h>
#endif

#ifndef S8_FUNC
#if defined(__CUDACC__)
#define S8_FUNC static inline __host__ __device__
#else
#define S8_FUNC static inline
#endif
#endif

#ifndef S8_THREAD
#if defined(__METAL_VERSION__)
#define S8_THREAD thread
#else
#define S8_THREAD
#endif
#endif

#ifndef S8_NO_UNROLL
#if defined(__METAL_VERSION__)
#define S8_NO_UNROLL 1
#else
#define S8_NO_UNROLL 0
#endif
#endif

#if defined(__METAL_VERSION__)
#define S8_FABS(x) metal::fabs(x)
#define S8_FMA(a, b, c) metal::fma(a, b, c)
#else
#define S8_FABS(x) fabsf(x)
#define S8_FMA(a, b, c) fmaf(a, b, c)
#endif

#if S8_NO_UNROLL
#define S8_UNROLL
#elif defined(__CUDACC__) || defined(__METAL_VERSION__)
#define S8_UNROLL _Pragma("unroll")
#elif defined(__clang__)
#define S8_UNROLL _Pragma("clang loop unroll(full)")
#elif defined(__GNUC__)
#define S8_UNROLL _Pragma("GCC unroll 8")
#else
#define S8_UNROLL
#endif

// Solves A x = b, where m = [A | b] (m[i][0..7] = row i of A, m[i][8] = b[i]), in place: on
// return, m[i][8] = x[i]; the rest of m is overwritten (the upper triangle of U, the reciprocals
// of its pivots on the diagonal). Returns false if a pivot is zero or NaN (A singular in float,
// or a NaN in the pivot's column): x is then not finite or meaningless. Other non-finite entries
// can give a non-finite x with true.
S8_FUNC bool S8Solve(S8_THREAD float (&m)[8][9])
{
  bool ok = true;
  S8_UNROLL
  for (int k = 0; k < 8; k++) {
    // The pivot: the first entry of largest magnitude in column k, rows k..7
    int p = k;
    float big = S8_FABS(m[k][k]);
    S8_UNROLL
    for (int i = k + 1; i < 8; i++) {
      const float a = S8_FABS(m[i][k]);
      if (a > big) {
        big = a;
        p = i;
      }
    }
    // Swap rows k and p (columns k..8; the columns before k are no longer used)
#if S8_NO_UNROLL
    if (p != k) {
      for (int j = k; j < 9; j++) {
        const float t = m[p][j];
        m[p][j] = m[k][j];
        m[k][j] = t;
      }
    }
#else
    S8_UNROLL
    for (int i = k + 1; i < 8; i++) {
      if (i == p) {
        S8_UNROLL
        for (int j = k; j < 9; j++) {
          const float t = m[i][j];
          m[i][j] = m[k][j];
          m[k][j] = t;
        }
      }
    }
#endif
    ok = ok && (big > 0.0f);   // false for 0 and NaN (NaN only where fast math keeps NaNs)
    const float r = 1.0f / m[k][k];
    m[k][k] = r;
    // Eliminate column k below the pivot
    S8_UNROLL
    for (int i = k + 1; i < 8; i++) {
      const float l = m[i][k] * r;
      S8_UNROLL
      for (int j = k + 1; j < 9; j++)
        m[i][j] = S8_FMA(-l, m[k][j], m[i][j]);
    }
  }
  // Back substitution, row oriented: x[i] = (b[i] - sum_{j>i} U[i][j] x[j]) / U[i][i]
  S8_UNROLL
  for (int i = 7; i >= 0; i--) {
    float s = m[i][8];
    S8_UNROLL
    for (int j = i + 1; j < 8; j++)
      s = S8_FMA(-m[i][j], m[j][8], s);
    m[i][8] = s * m[i][i];
  }
  return ok;
}

#undef S8_FABS
#undef S8_FMA
#undef S8_UNROLL

#endif  // S8_SOLVE8_H_
