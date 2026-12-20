// SPDX-License-Identifier: Apache-2.0
// Ported from DodoidOfficial/project-906 (Apache-2.0),
// https://github.com/DodoidOfficial/project-906
// gfx906 W4A8 dot4 primitives.
//
// WHY INLINE ASM. The clang builtin __builtin_amdgcn_sdot4 compiles for
// -mcpu=gfx906 to NO dot instruction at all - it is expanded into ~30 scalar
// operations (v_cndmask_b32_e32, v_mul_f16_e32, v_madmk_f16, ...). The same
// source for -mcpu=gfx908 emits v_dot8c_i32_i4_e32, i.e. the AMDGPU backend
// selects dot instructions for gfx908+ only. The ASSEMBLER, however, accepts
// v_dot4_i32_i8 for gfx906 (llvm-mc -mcpu=gfx906 -> exit 0, object
// disassembles to v_dot4_i32_i8), and the instruction executes correctly on an
// MI50. So the dot has to be reached through inline asm.
//
// SEMANTICS (measured lane by lane on an MI50): the result is
//     sum_{i=0..3} a[i] * b[i]
// over the four int8 lanes, little-endian within each 32-bit word, SIGNED, with
// no lane reversal and no signed/unsigned asymmetry. Plain dp4a.
//
// OPERAND ORDER is VOP3-style: dst, src1, src2, src0. The 4th operand (src0)
// is an addend and 0 is fine; a separate clamp modifier exists for saturation.
//
// ILP. The gfx906 dot study measured ~22 TOPS for a dependency-chained dot4 and
// ~43-44 TOPS with four independent accumulators. The helpers below therefore
// issue FOUR dot4 per weight word into FOUR separate accumulators; callers must
// keep them independent.

#pragma once

// The gfx906 dot4 primitives need HIP's device attributes. __forceinline__ is
// a torch/all.h macro in the .cu files, so define the HIP equivalents here and
// keep the header self-contained: it is also compiled standalone by
// tests/gfx906_dot4_primitives.py, which does not put torch on the include path.
#include <hip/hip_runtime.h>

#include <cstdint>

#if !defined(__forceinline__)
#define __forceinline__ inline __attribute__((always_inline))
#endif
#if !defined(__device__)
#define __device__ __attribute__((device))
#endif

// One dot4: r += sum_i a[i]*b[i] over the four int8 lanes of a and b.
// The 4th operand (src0) is an addend.
__device__ __forceinline__ int32_t gfx906_dot4_i8(
    int32_t a, int32_t b, int32_t acc) {
  int32_t r;
  asm volatile("v_dot4_i32_i8 %0, %1, %2, %3"
               : "=v"(r)
               : "v"(a), "v"(b), "v"(0));
  return r + acc;
}

// Four INDEPENDENT dot4 accumulators over one 32-bit weight word.
// `wa`/`wb` hold four int8 lanes each; `acc[0..3]` are the accumulators.
// Returns nothing; the caller sums acc[] with the weight/activation scales.
//
// The weight word here is already the int8 operand (i.e. (q - zero) packed
// into four int8 lanes); the activation word is the int8 activation.
__device__ __forceinline__ void gfx906_dot4_i8_ilp4(
    int32_t wa0, int32_t wb0, int32_t wa1, int32_t wb1,
    int32_t wa2, int32_t wb2, int32_t wa3, int32_t wb3,
    int32_t& acc0, int32_t& acc1, int32_t& acc2, int32_t& acc3) {
  // FOUR DIFFERENT data pairs, FOUR accumulators. That is what ILP means: the
  // four dots are independent, so they can issue concurrently.
  //
  // (An earlier version of this helper issued four dots on the SAME (a, b)
  // pair, which computes the same product FOUR TIMES - a 4x wrong value and 4x
  // the instructions. The bench caught it: got -5280, expected -1320.)
  int32_t r0, r1, r2, r3;
  asm volatile("v_dot4_i32_i8 %0, %1, %2, %3"
               : "=v"(r0) : "v"(wa0), "v"(wb0), "v"(0));
  asm volatile("v_dot4_i32_i8 %0, %1, %2, %3"
               : "=v"(r1) : "v"(wa1), "v"(wb1), "v"(0));
  asm volatile("v_dot4_i32_i8 %0, %1, %2, %3"
               : "=v"(r2) : "v"(wa2), "v"(wb2), "v"(0));
  asm volatile("v_dot4_i32_i8 %0, %1, %2, %3"
               : "=v"(r3) : "v"(wa3), "v"(wb3), "v"(0));
  acc0 += r0;
  acc1 += r1;
  acc2 += r2;
  acc3 += r3;
}

// Direct-accumulate form: acc = dot4(a, b) + acc in one instruction, with the
// accumulator used as the VOP3 src0 addend. Avoids the extra 4 vector adds per
// ilp4 call that the =v(0) form needs.
__device__ __forceinline__ void gfx906_dot4_i8_ilp4_acc(
    int32_t wa0, int32_t wb0, int32_t wa1, int32_t wb1,
    int32_t wa2, int32_t wb2, int32_t wa3, int32_t wb3,
    int32_t& acc0, int32_t& acc1, int32_t& acc2, int32_t& acc3) {
  asm volatile("v_dot4_i32_i8 %0, %1, %2, %0" : "+v"(acc0) : "v"(wa0), "v"(wb0));
  asm volatile("v_dot4_i32_i8 %0, %1, %2, %0" : "+v"(acc1) : "v"(wa1), "v"(wb1));
  asm volatile("v_dot4_i32_i8 %0, %1, %2, %0" : "+v"(acc2) : "v"(wa2), "v"(wb2));
  asm volatile("v_dot4_i32_i8 %0, %1, %2, %0" : "+v"(acc3) : "v"(wa3), "v"(wb3));
}

// ---------------------------------------------------------------------------
// Converting the checkpoint's packed int4 weights into int8 dot operands.
//
// The checkpoint stores int4b8: each int32 holds EIGHT 4-bit values, nibble i
// at bits 4i..4i+3, little-endian within the word (i.e. nibble i is K-element
// w*8 + i). The dequantised value is `q * scale - zero * scale`, so the int8
// operand for the dot is `(q - zero)`, which lies in -15..15 and therefore fits
// int8 EXACTLY - the int8 path reproduces the fp16 dequant bitwise.
//
// The result is two int32 words per 8 weights:
//     word_lo = lanes for k+0..k+3
//     word_hi = lanes for k+4..k+7
// and the nibble order inside each word is the same as the source word, so the
// activation word must be built in the SAME order (see gfx906_pack4_i8).
//
// The zero point is stored in the same packed layout (`b_qzeros`), so the
// subtraction is a nibble-wise subtract of two packed words.
// Pack four int8 values into one int32 (little-endian lanes).
__device__ __forceinline__ int32_t gfx906_pack4_i8(int32_t v0, int32_t v1,
                                                     int32_t v2, int32_t v3) {
  return (v0 & 0xFF) | ((v1 & 0xFF) << 8) | ((v2 & 0xFF) << 16) |
         ((v3 & 0xFF) << 24);
}

__device__ __forceinline__ void gfx906_unpack4_to_i8(
    uint32_t qw, uint32_t zw, int32_t& w_lo, int32_t& w_hi) {
  // A packed int32 holds EIGHT 4-bit weights:
  //     bits  0-3  weight 0      bits 16-19 weight 4
  //     bits  4-7  weight 1      bits 20-23 weight 5
  //     bits  8-11 weight 2      bits 24-27 weight 6
  //     bits 12-15 weight 3      bits 28-31 weight 7
  // and the ZERO point is stored in the same packed layout.
  //
  // dot4 consumes FOUR int8 lanes per word, so the eight weights split into
  // two words:
  //     word_lo lanes = weights 0,1,2,3
  //     word_hi lanes = weights 4,5,6,7
  //
  // Each nibble must be extracted individually: nibbles 0 and 1 share byte 0
  // (low nibble, high nibble), so a byte is NOT one 4-bit field. The value is
  // (q - zero), which is -15..15 and fits int8 exactly.
  auto lane = [](uint32_t q, uint32_t z, int shift) -> int32_t {
    int qn = (int)((q >> shift) & 0xF);
    int zn = (int)((z >> shift) & 0xF);
    return (int32_t)(qn - zn);
  };
  w_lo = gfx906_pack4_i8(lane(qw, zw, 0), lane(qw, zw, 4), lane(qw, zw, 8),
                         lane(qw, zw, 12));
  w_hi = gfx906_pack4_i8(lane(qw, zw, 16), lane(qw, zw, 20), lane(qw, zw, 24),
                         lane(qw, zw, 28));
}

// ---------------------------------------------------------------------------
// v_dot8_i32_i4: int4 x int4.
//
// Verified on an MI50: same-lane, signed. nibbles [5,6,7,-8,1,2,3,4] x ones
// gives 20, i.e. the sum of the signed nibbles.
//
// dot8 consumes EIGHT int4 lanes, which is TWO int32 words: the low word holds
// nibbles 0..3 (k+0..k+3) and the high word nibbles 4..7 (k+4..k+7).
__device__ __forceinline__ int32_t gfx906_dot8_i4(int32_t a, int32_t b,
                                                  int32_t acc) {
  int32_t r;
  asm volatile("v_dot8_i32_i4 %0, %1, %2, %3"
               : "=v"(r) : "v"(a), "v"(b), "v"(0));
  return r + acc;
}

// FOUR independent dot8 accumulators (the ILP requirement).
__device__ __forceinline__ void gfx906_dot8_i4_ilp4(
    int32_t wa0, int32_t wb0, int32_t wa1, int32_t wb1,
    int32_t wa2, int32_t wb2, int32_t wa3, int32_t wb3,
    int32_t& acc0, int32_t& acc1, int32_t& acc2, int32_t& acc3) {
  // FOUR DIFFERENT data pairs, four accumulators (see the dot4 note).
  int32_t r0, r1, r2, r3;
  asm volatile("v_dot8_i32_i4 %0, %1, %2, %3" : "=v"(r0) : "v"(wa0), "v"(wb0), "v"(0));
  asm volatile("v_dot8_i32_i4 %0, %1, %2, %3" : "=v"(r1) : "v"(wa1), "v"(wb1), "v"(0));
  asm volatile("v_dot8_i32_i4 %0, %1, %2, %3" : "=v"(r2) : "v"(wa2), "v"(wb2), "v"(0));
  asm volatile("v_dot8_i32_i4 %0, %1, %2, %3" : "=v"(r3) : "v"(wa3), "v"(wb3), "v"(0));
  acc0 += r0; acc1 += r1; acc2 += r2; acc3 += r3;
}
