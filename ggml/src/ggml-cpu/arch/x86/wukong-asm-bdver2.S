/* ============================================================================
 * wukong-asm-bdver2.S — Piledriver (bdver2) 128-bit XOP + FMA4 + F16C GAS kernels
 *
 * Built when GGML_WUKONG_BDVER2_ASM=ON. Uses GAS (.S) so GCC and Clang assemble
 * directly with no external NASM dependency.
 *
 * Pass III Evolution (bdver2 microarchitecture tuned):
 *   1. Pointer-walking Q8_0 GEMV ([r10 + disp8]): shrinks weight loads from
 *      10-byte SIB+disp32 to 5-byte disp8 (2x decode density in Piledriver's
 *      16B/cycle fetch window).
 *   2. Once-per-block -128 guard (vptest + out-of-line exact slow path):
 *      eliminates 48 uops & 8 PdFPMMA cycles/block on fast path (Q8_0 [-127,127]),
 *      cutting llvm-mca block cycles ~56 -> ~28 while staying bit-exact on -128.
 *   3. Early overlapped F16C scale conversion (vcvtph2ps + vmulps before chunks)
 *      and L2/L3-friendly prefetcht0 (replacing prefetchnta for Q8_0).
 *   4. Added ggml_gemv_q4_K_4x4_bdver2_asm: 2x block unroll (acc0/min0, acc1/min1),
 *      2-way int16 nibble sums (p16_a/p16_b), zero register spills across sb=0..3,
 *      vbroadcastss m32 activation loads, XOP vpmadcswd, FMA4 vfmaddps, F16C.
 *
 * Calling conventions (SysV AMD64 ELF64 & Win64 COFF):
 *   void ggml_gemv_q8_0_4x4_bdver2_asm(int n, float * s, size_t bs,
 *       const void * vx, const void * vy, int nr, int nc);
 *   void ggml_gemm_q8_0_4x4_bdver2_asm(int n, float * s, size_t bs,
 *       const void * vx, const void * vy, int nr, int nc);
 *   void ggml_gemv_q4_K_4x4_bdver2_asm(int n, float * s, size_t bs,
 *       const void * vx, const void * vy, int nr, int nc);
 * ============================================================================ */

.intel_syntax noprefix

#define BLOCK_Q8_0_SIZE    34
#define BLOCK_Q8_0X4_SIZE  136
#define BLOCK_Q8_K_SIZE    292
#define BLOCK_Q4_KX4_SIZE  576

#if defined(_WIN32)
.section .rdata,"dr"
#else
.section .rodata
#endif
.align 16
bdver2_ones16:
    .word 1, 1, 1, 1, 1, 1, 1, 1
bdver2_one8:
    .byte 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1
bdver2_m128:
    .byte 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80
    .byte 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80
bdver2_c256:
    .word 256, 256, 256, 256, 256, 256, 256, 256
bdver2_m63:
    .byte 0x3F, 0x3F, 0x3F, 0x3F, 0x3F, 0x3F, 0x3F, 0x3F
    .byte 0x3F, 0x3F, 0x3F, 0x3F, 0x3F, 0x3F, 0x3F, 0x3F
bdver2_m48:
    .byte 0x30, 0x30, 0x30, 0x30, 0x30, 0x30, 0x30, 0x30
    .byte 0x30, 0x30, 0x30, 0x30, 0x30, 0x30, 0x30, 0x30
bdver2_m15:
    .byte 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F
    .byte 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F

.text

/* ============================================================================
 * Out-of-line exact -128 slow-path helpers (keeps hot loops compact in L1i)
 * ============================================================================ */

/* GEMV slow helper:
 *   Inputs:  r10 = block_q8_0x4*, r11 = block_q8_0*, xmm2 = a_lo, xmm3 = a_hi,
 *            xmm10 = ones16, xmm12 = m128
 *   Output:  xmm0 = int32 dot[0..3]
 *   Preserves: xmm2, xmm3, xmm8..10, xmm12, xmm13, all GPRs */
.macro GEMV_SLOW_CHUNK w_off, a_reg, shuf_imm, acc_reg
    vmovdqu    xmm4, xmmword ptr [r10 + \w_off]
    vpshufd    xmm5, \a_reg, \shuf_imm
    vpsignb    xmm6, xmm4, xmm4
    vpsignb    xmm15, xmm5, xmm4
    vpmaddubsw xmm15, xmm6, xmm15
    vpmadcswd  \acc_reg, xmm15, xmm10, \acc_reg
    vpcmpeqb   xmm5, xmm5, xmm12
    vpcmpgtb   xmm4, xmm14, xmm4
    vpand      xmm4, xmm5, xmm4
    vpand      xmm4, xmm6, xmm4
    vpmaddubsw xmm4, xmm4, xmm11
    vpaddw     xmm7, xmm7, xmm4
.endm

#if !defined(_WIN32)
.type bdver2_gemv_slow_block, @function
#endif
bdver2_gemv_slow_block:
    vmovdqa    xmm11, xmmword ptr [rip + bdver2_one8]
    vpxor      xmm14, xmm14, xmm14
    vpxor      xmm0,  xmm0,  xmm0
    vpxor      xmm1,  xmm1,  xmm1
    vpxor      xmm7,  xmm7,  xmm7
    GEMV_SLOW_CHUNK   8, xmm2, 0x00, xmm0
    GEMV_SLOW_CHUNK  24, xmm2, 0x55, xmm1
    GEMV_SLOW_CHUNK  40, xmm2, 0xAA, xmm0
    GEMV_SLOW_CHUNK  56, xmm2, 0xFF, xmm1
    GEMV_SLOW_CHUNK  72, xmm3, 0x00, xmm0
    GEMV_SLOW_CHUNK  88, xmm3, 0x55, xmm1
    GEMV_SLOW_CHUNK 104, xmm3, 0xAA, xmm0
    GEMV_SLOW_CHUNK 120, xmm3, 0xFF, xmm1
    vpaddd     xmm0, xmm0, xmm1
    vpmadcswd  xmm0, xmm7, xmmword ptr [rip + bdver2_c256], xmm0
    ret
#if !defined(_WIN32)
.size bdver2_gemv_slow_block, .-bdver2_gemv_slow_block
#endif

/* ============================================================================
 * Q8_0 4x4 GEMV (pointer-walking, 5-byte disp8 loads, 2x unrolled)
 * ============================================================================ */
.macro GEMV_FAST_CHUNK w_off, a_reg, shuf_imm, acc_reg
    vmovdqu    xmm4, xmmword ptr [r10 + \w_off]
    vpshufd    xmm5, \a_reg, \shuf_imm
    vpsignb    xmm6, xmm4, xmm4
    vpsignb    xmm15, xmm5, xmm4
    vpmaddubsw xmm15, xmm6, xmm15
    vpmadcswd  \acc_reg, xmm15, xmm10, \acc_reg
.endm

.macro GEMV_4X4_BLOCK sum_reg
    vmovdqu    xmm2, xmmword ptr [r11 + 2]
    vmovdqu    xmm3, xmmword ptr [r11 + 18]
    vmovq      xmm13, qword ptr [r10]
    vcvtph2ps  xmm13, xmm13
    vmovd      xmm14, dword ptr [r11]
    vcvtph2ps  xmm14, xmm14
    vpermilps  xmm14, xmm14, 0
    vmulps     xmm13, xmm13, xmm14

    vpcmpeqb   xmm4, xmm2, xmm12
    vpcmpeqb   xmm5, xmm3, xmm12
    vpor       xmm4, xmm4, xmm5
    vptest     xmm4, xmm4
    jnz        .Lgemv_slow_\@

    vpxor      xmm0, xmm0, xmm0
    vpxor      xmm1, xmm1, xmm1
    GEMV_FAST_CHUNK   8, xmm2, 0x00, xmm0
    GEMV_FAST_CHUNK  24, xmm2, 0x55, xmm1
    GEMV_FAST_CHUNK  40, xmm2, 0xAA, xmm0
    GEMV_FAST_CHUNK  56, xmm2, 0xFF, xmm1
    GEMV_FAST_CHUNK  72, xmm3, 0x00, xmm0
    GEMV_FAST_CHUNK  88, xmm3, 0x55, xmm1
    GEMV_FAST_CHUNK 104, xmm3, 0xAA, xmm0
    GEMV_FAST_CHUNK 120, xmm3, 0xFF, xmm1
    vpaddd     xmm0, xmm0, xmm1
    jmp        .Lgemv_done_\@
.Lgemv_slow_\@:
    call       bdver2_gemv_slow_block
.Lgemv_done_\@:
    vcvtdq2ps  xmm3, xmm0
    vfmaddps   \sum_reg, xmm3, xmm13, \sum_reg
.endm

.macro GEMV_4X4_BODY
    shr        edi, 5                    /* nb = n >> 5 */
    test       edi, edi
    jz         9f
    shr        edx, 2                    /* groups = nc >> 2 */
    test       edx, edx
    jz         9f

    imul       rcx, rdi, BLOCK_Q8_0X4_SIZE
    vmovdqa    xmm10, xmmword ptr [rip + bdver2_ones16]
    vmovdqa    xmm12, xmmword ptr [rip + bdver2_m128]

1:  /* group loop */
    cmp        rdx, 1
    jbe        2f
    prefetcht0 [r10 + rcx]
2:
    vxorps     xmm8, xmm8, xmm8
    vxorps     xmm9, xmm9, xmm9
    mov        r11, rsi                  /* a = vy */
    lea        rdi, [r10 + rcx - BLOCK_Q8_0X4_SIZE]
    lea        rax, [r10 + rcx]          /* group end */
    cmp        r10, rdi
    jae        4f

3:  /* 2x unrolled block loop */
    prefetcht0 [r10 + 3 * BLOCK_Q8_0X4_SIZE]
    GEMV_4X4_BLOCK xmm8
    add        r10, BLOCK_Q8_0X4_SIZE
    add        r11, BLOCK_Q8_0_SIZE
    GEMV_4X4_BLOCK xmm9
    add        r10, BLOCK_Q8_0X4_SIZE
    add        r11, BLOCK_Q8_0_SIZE
    cmp        r10, rdi
    jb         3b

4:  /* tail block */
    cmp        r10, rax
    jae        5f
    GEMV_4X4_BLOCK xmm8
    add        r10, BLOCK_Q8_0X4_SIZE

5:
    vaddps     xmm8, xmm8, xmm9
    vmovups    xmmword ptr [r9], xmm8
    add        r9, 16
    dec        rdx
    jnz        1b
9:
.endm

/* ============================================================================
 * ggml_gemv_q8_0_4x4_bdver2_asm
 * ============================================================================ */
.globl ggml_gemv_q8_0_4x4_bdver2_asm
#if !defined(_WIN32)
.type ggml_gemv_q8_0_4x4_bdver2_asm, @function
#endif
ggml_gemv_q8_0_4x4_bdver2_asm:
#if defined(_WIN32)
    push       rsi
    push       rdi
    sub        rsp, 168
    vmovaps    xmmword ptr [rsp +   0], xmm6
    vmovaps    xmmword ptr [rsp +  16], xmm7
    vmovaps    xmmword ptr [rsp +  32], xmm8
    vmovaps    xmmword ptr [rsp +  48], xmm9
    vmovaps    xmmword ptr [rsp +  64], xmm10
    vmovaps    xmmword ptr [rsp +  80], xmm11
    vmovaps    xmmword ptr [rsp +  96], xmm12
    vmovaps    xmmword ptr [rsp + 112], xmm13
    vmovaps    xmmword ptr [rsp + 128], xmm14
    vmovaps    xmmword ptr [rsp + 144], xmm15

    mov        edi, ecx                   /* n */
    mov        r10, r9                    /* vx */
    mov        rsi, qword ptr [rsp + 224] /* vy = [rsp + 168 + 16 + 40] */
    mov        r9, rdx                    /* s */
    mov        edx, dword ptr [rsp + 240] /* nc = [rsp + 168 + 16 + 56] */

    GEMV_4X4_BODY

    vmovaps    xmm6,  xmmword ptr [rsp +   0]
    vmovaps    xmm7,  xmmword ptr [rsp +  16]
    vmovaps    xmm8,  xmmword ptr [rsp +  32]
    vmovaps    xmm9,  xmmword ptr [rsp +  48]
    vmovaps    xmm10, xmmword ptr [rsp +  64]
    vmovaps    xmm11, xmmword ptr [rsp +  80]
    vmovaps    xmm12, xmmword ptr [rsp +  96]
    vmovaps    xmm13, xmmword ptr [rsp + 112]
    vmovaps    xmm14, xmmword ptr [rsp + 128]
    vmovaps    xmm15, xmmword ptr [rsp + 144]
    add        rsp, 168
    pop        rdi
    pop        rsi
    ret
#else
    mov        r10, rcx                  /* vx */
    mov        r9, rsi                   /* s */
    mov        rsi, r8                   /* vy */
    mov        edx, dword ptr [rsp + 8]  /* nc */

    GEMV_4X4_BODY
    ret
.size ggml_gemv_q8_0_4x4_bdver2_asm, .-ggml_gemv_q8_0_4x4_bdver2_asm
#endif

/* ============================================================================
 * Q8_0 4x4 GEMM (once-per-block -128 guard + out-of-line slow helper)
 * ============================================================================ */
.macro GEMM_SLOW_ROW m_shuf, acc_reg
    vpshufd    xmm7, xmm6, \m_shuf
    vpsignb    xmm12, xmm7, xmm4
    vpmaddubsw xmm12, xmm5, xmm12
    vpmadcswd  \acc_reg, xmm12, xmmword ptr [rip + bdver2_ones16], \acc_reg
    vpcmpeqb   xmm7, xmm7, xmm13
    vpand      xmm7, xmm7, xmm15
    vpand      xmm7, xmm5, xmm7
    vpmaddubsw xmm7, xmm7, xmmword ptr [rip + bdver2_one8]
    vpmadcswd  \acc_reg, xmm7, xmmword ptr [rip + bdver2_c256], \acc_reg
.endm

.macro GEMM_SLOW_CHUNK off
    vmovdqu    xmm4, xmmword ptr [r10 + rax + \off]
    vmovdqu    xmm6, xmmword ptr [r11 + rax + \off]
    vpsignb    xmm5, xmm4, xmm4
    vpcmpgtb   xmm15, xmm14, xmm4
    GEMM_SLOW_ROW 0x00, xmm0
    GEMM_SLOW_ROW 0x55, xmm1
    GEMM_SLOW_ROW 0xAA, xmm2
    GEMM_SLOW_ROW 0xFF, xmm3
.endm

#if !defined(_WIN32)
.type bdver2_gemm_slow_block, @function
#endif
bdver2_gemm_slow_block:
    vpxor      xmm0, xmm0, xmm0
    vpxor      xmm1, xmm1, xmm1
    vpxor      xmm2, xmm2, xmm2
    vpxor      xmm3, xmm3, xmm3
    GEMM_SLOW_CHUNK   8
    GEMM_SLOW_CHUNK  24
    GEMM_SLOW_CHUNK  40
    GEMM_SLOW_CHUNK  56
    GEMM_SLOW_CHUNK  72
    GEMM_SLOW_CHUNK  88
    GEMM_SLOW_CHUNK 104
    GEMM_SLOW_CHUNK 120
    ret
#if !defined(_WIN32)
.size bdver2_gemm_slow_block, .-bdver2_gemm_slow_block
#endif

.macro GEMM_FAST_ROW m_shuf, acc_reg
    vpshufd    xmm7, xmm6, \m_shuf
    vpsignb    xmm12, xmm7, xmm4
    vpmaddubsw xmm12, xmm5, xmm12
    vpmadcswd  \acc_reg, xmm12, xmm15, \acc_reg
.endm

.macro GEMM_FAST_CHUNK off
    vmovdqu    xmm4, xmmword ptr [r10 + rax + \off]
    vmovdqu    xmm6, xmmword ptr [r11 + rax + \off]
    vpsignb    xmm5, xmm4, xmm4
    GEMM_FAST_ROW 0x00, xmm0
    GEMM_FAST_ROW 0x55, xmm1
    GEMM_FAST_ROW 0xAA, xmm2
    GEMM_FAST_ROW 0xFF, xmm3
.endm

.macro GEMM_CHECK_M128 off
    vpcmpeqb   xmm7, xmm13, xmmword ptr [r11 + rax + \off]
    vpor       xmm4, xmm4, xmm7
.endm

.macro GEMM_4X4_BODY
    shr        edi, 5                    /* nb = n >> 5 */
    test       edi, edi
    jz         9f
    shr        ebp, 2                    /* nr_groups = nr >> 2 */
    test       ebp, ebp
    jz         9f
    shr        r8d, 2                    /* nc_groups = nc >> 2 */
    test       r8d, r8d
    jz         9f

    imul       rcx, rdi, BLOCK_Q8_0X4_SIZE
    shl        rsi, 2                    /* bs_bytes = bs * 4 */
    lea        r12, [rsi + rsi * 2]      /* 3 * bs_bytes */
    lea        r14, [rsi * 4]            /* 4 * bs_bytes */

    vmovdqa    xmm13, xmmword ptr [rip + bdver2_m128]
    vpxor      xmm14, xmm14, xmm14

1:  /* y loop */
    mov        r10, r15                  /* b_base = vx */
    mov        r9, r13                   /* out_ptr = out_row_ptr */
    mov        rdx, r8                   /* x = nc_groups */

2:  /* x loop */
    cmp        rdx, 1
    jbe        3f
    prefetcht0 [r10 + rcx]
3:
    vxorps     xmm8,  xmm8,  xmm8
    vxorps     xmm9,  xmm9,  xmm9
    vxorps     xmm10, xmm10, xmm10
    vxorps     xmm11, xmm11, xmm11
    xor        eax, eax

4:  /* l block loop */
    prefetcht0 [r10 + rax + 2 * BLOCK_Q8_0X4_SIZE]

    vpcmpeqb   xmm4, xmm13, xmmword ptr [r11 + rax + 8]
    GEMM_CHECK_M128  24
    GEMM_CHECK_M128  40
    GEMM_CHECK_M128  56
    GEMM_CHECK_M128  72
    GEMM_CHECK_M128  88
    GEMM_CHECK_M128 104
    GEMM_CHECK_M128 120
    vptest     xmm4, xmm4
    jnz        5f

    vmovdqa    xmm15, xmmword ptr [rip + bdver2_ones16]
    vpxor      xmm0, xmm0, xmm0
    vpxor      xmm1, xmm1, xmm1
    vpxor      xmm2, xmm2, xmm2
    vpxor      xmm3, xmm3, xmm3
    GEMM_FAST_CHUNK   8
    GEMM_FAST_CHUNK  24
    GEMM_FAST_CHUNK  40
    GEMM_FAST_CHUNK  56
    GEMM_FAST_CHUNK  72
    GEMM_FAST_CHUNK  88
    GEMM_FAST_CHUNK 104
    GEMM_FAST_CHUNK 120
    jmp        6f
5:
    call       bdver2_gemm_slow_block
6:
    vmovq      xmm4, qword ptr [r10 + rax]
    vcvtph2ps  xmm4, xmm4
    vmovq      xmm5, qword ptr [r11 + rax]
    vcvtph2ps  xmm5, xmm5

    vpermilps  xmm6, xmm5, 0x00
    vmulps     xmm6, xmm4, xmm6
    vcvtdq2ps  xmm7, xmm0
    vfmaddps   xmm8, xmm7, xmm6, xmm8

    vpermilps  xmm6, xmm5, 0x55
    vmulps     xmm6, xmm4, xmm6
    vcvtdq2ps  xmm7, xmm1
    vfmaddps   xmm9, xmm7, xmm6, xmm9

    vpermilps  xmm6, xmm5, 0xAA
    vmulps     xmm6, xmm4, xmm6
    vcvtdq2ps  xmm7, xmm2
    vfmaddps   xmm10, xmm7, xmm6, xmm10

    vpermilps  xmm6, xmm5, 0xFF
    vmulps     xmm6, xmm4, xmm6
    vcvtdq2ps  xmm7, xmm3
    vfmaddps   xmm11, xmm7, xmm6, xmm11

    add        rax, BLOCK_Q8_0X4_SIZE
    cmp        rax, rcx
    jb         4b

    vmovups    xmmword ptr [r9],            xmm8
    vmovups    xmmword ptr [r9 + rsi],      xmm9
    vmovups    xmmword ptr [r9 + rsi * 2],  xmm10
    vmovups    xmmword ptr [r9 + r12],      xmm11

    add        r9, 16
    add        r10, rcx
    dec        rdx
    jnz        2b

    add        r11, rcx
    add        r13, r14
    dec        ebp
    jnz        1b
9:
.endm

/* ============================================================================
 * ggml_gemm_q8_0_4x4_bdver2_asm
 * ============================================================================ */
.globl ggml_gemm_q8_0_4x4_bdver2_asm
#if !defined(_WIN32)
.type ggml_gemm_q8_0_4x4_bdver2_asm, @function
#endif
ggml_gemm_q8_0_4x4_bdver2_asm:
    push       rbx
    push       rbp
    push       r12
    push       r13
    push       r14
    push       r15
#if defined(_WIN32)
    push       rsi
    push       rdi
    sub        rsp, 168
    vmovaps    xmmword ptr [rsp +   0], xmm6
    vmovaps    xmmword ptr [rsp +  16], xmm7
    vmovaps    xmmword ptr [rsp +  32], xmm8
    vmovaps    xmmword ptr [rsp +  48], xmm9
    vmovaps    xmmword ptr [rsp +  64], xmm10
    vmovaps    xmmword ptr [rsp +  80], xmm11
    vmovaps    xmmword ptr [rsp +  96], xmm12
    vmovaps    xmmword ptr [rsp + 112], xmm13
    vmovaps    xmmword ptr [rsp + 128], xmm14
    vmovaps    xmmword ptr [rsp + 144], xmm15

    mov        edi, ecx
    mov        r13, rdx
    mov        rsi, r8
    mov        r15, r9
    mov        r11, qword ptr [rsp + 272]
    mov        ebp, dword ptr [rsp + 280]
    mov        r8d, dword ptr [rsp + 288]

    GEMM_4X4_BODY

    vmovaps    xmm6,  xmmword ptr [rsp +   0]
    vmovaps    xmm7,  xmmword ptr [rsp +  16]
    vmovaps    xmm8,  xmmword ptr [rsp +  32]
    vmovaps    xmm9,  xmmword ptr [rsp +  48]
    vmovaps    xmm10, xmmword ptr [rsp +  64]
    vmovaps    xmm11, xmmword ptr [rsp +  80]
    vmovaps    xmm12, xmmword ptr [rsp +  96]
    vmovaps    xmm13, xmmword ptr [rsp + 112]
    vmovaps    xmm14, xmmword ptr [rsp + 128]
    vmovaps    xmm15, xmmword ptr [rsp + 144]
    add        rsp, 168
    pop        rdi
    pop        rsi
#else
    mov        r13, rsi
    mov        rsi, rdx
    mov        r15, rcx
    mov        r11, r8
    mov        ebp, r9d
    mov        r8d, dword ptr [rsp + 56]

    GEMM_4X4_BODY
#endif
    pop        r15
    pop        r14
    pop        r13
    pop        r12
    pop        rbp
    pop        rbx
    ret
#if !defined(_WIN32)
.size ggml_gemm_q8_0_4x4_bdver2_asm, .-ggml_gemm_q8_0_4x4_bdver2_asm
#endif

/* ============================================================================
 * Q4_K 4x4 GEMV (128-bit XOP + FMA4 + F16C, 2x block unroll, 2-way p16)
 *
 * Register map:
 *   xmm8,  xmm9   = acc0, min0 (even blocks)
 *   xmm10, xmm11  = acc1, min1 (odd blocks)
 *   xmm12         = m15 (0x0F)
 *   xmm13         = iacc (int32)
 *   xmm14         = imin (int32)
 *   xmm15         = bs_pairs (int16[8])
 *   xmm0..xmm7    = scratch (p16_0a/0b, p16_1a/1b, nibbles, scales)
 * ============================================================================ */
/* Use explicit vbroadcastss + vpmaddubsw (100% bdver2 AVX1 + SSSE3) */
.macro Q4K_STEP qp_off, a_lo_off, a_hi_off, p0_reg, p1_reg
    vmovdqu     xmm4, xmmword ptr [r10 + \qp_off]
    vpand       xmm5, xmm4, xmm12
    vbroadcastss xmm6, dword ptr [r11 + \a_lo_off]
    vpmaddubsw  xmm5, xmm5, xmm6
    vpaddw      \p0_reg, \p0_reg, xmm5
    vpsrlw      xmm4, xmm4, 4
    vpand       xmm4, xmm4, xmm12
    vbroadcastss xmm7, dword ptr [r11 + \a_hi_off]
    vpmaddubsw  xmm4, xmm4, xmm7
    vpaddw      \p1_reg, \p1_reg, xmm4
.endm

.macro Q4K_SUBBLOCK sb_idx, bpair_imm
    /* r10 points to current 128-byte qs slice; rbx points to block_q4_Kx4 base; r11 points to current 64-byte q8_K.qs slice; r12 = block_q8_K base */
    vpxor       xmm0, xmm0, xmm0           /* p16_0a */
    vpxor       xmm1, xmm1, xmm1           /* p16_0b */
    vpxor       xmm2, xmm2, xmm2           /* p16_1a */
    vpxor       xmm3, xmm3, xmm3           /* p16_1b */

    Q4K_STEP   0,  0, 32, xmm0, xmm2
    Q4K_STEP  16,  4, 36, xmm1, xmm3
    Q4K_STEP  32,  8, 40, xmm0, xmm2
    Q4K_STEP  48, 12, 44, xmm1, xmm3
    Q4K_STEP  64, 16, 48, xmm0, xmm2
    Q4K_STEP  80, 20, 52, xmm1, xmm3
    Q4K_STEP  96, 24, 56, xmm0, xmm2
    Q4K_STEP 112, 28, 60, xmm1, xmm3

    vpaddw      xmm0, xmm0, xmm1           /* p16_0 */
    vpaddw      xmm2, xmm2, xmm3           /* p16_1 */

    vmovdqu     xmm4, xmmword ptr [rbx + 16] /* sc_a */
    vmovdqu     xmm5, xmmword ptr [rbx + 32] /* sc_b */
.if \sb_idx < 2
    vpand       xmm4, xmm4, xmmword ptr [rip + bdver2_m63]
    vpand       xmm5, xmm5, xmmword ptr [rip + bdver2_m63]
.else
    vmovdqu     xmm6, xmmword ptr [rbx + 48] /* sc_c */
    vpsrlw      xmm4, xmm4, 2
    vpand       xmm4, xmm4, xmmword ptr [rip + bdver2_m48]
    vpand       xmm7, xmm6, xmm12
    vpor        xmm4, xmm4, xmm7
    vpsrlw      xmm5, xmm5, 2
    vpand       xmm5, xmm5, xmmword ptr [rip + bdver2_m48]
    vpsrlw      xmm6, xmm6, 4
    vpand       xmm6, xmm6, xmm12
    vpor        xmm5, xmm5, xmm6
.endif
.if (\sb_idx & 1) == 1
    vpsrldq     xmm4, xmm4, 8
    vpsrldq     xmm5, xmm5, 8
.endif
    vpmovzxbw   xmm6, xmm4
    vpunpcklwd  xmm7, xmm6, xmm6           /* sc_ev */
    vpunpckhwd  xmm6, xmm6, xmm6           /* sc_od */
    vpmadcswd   xmm13, xmm0, xmm7, xmm13   /* iacc += p16_0 * sc_ev */
    vpmadcswd   xmm13, xmm2, xmm6, xmm13   /* iacc += p16_1 * sc_od */

    vpmovzxbw   xmm5, xmm5
    vpsrldq     xmm0, xmm5, 8
    vpunpcklwd  xmm5, xmm5, xmm0           /* mn_pr */
    vpshufd     xmm0, xmm15, \bpair_imm    /* bpair */
    vpmadcswd   xmm14, xmm5, xmm0, xmm14   /* imin += mn_pr * bpair */
.endm

/* Process one block_q4_Kx4 at [rbx] + block_q8_K at [r12], accumulating into acc_reg/min_reg */
.macro Q4K_BLOCK acc_reg, min_reg
    vmovdqu     xmm0, xmmword ptr [r12 + 260]
    vphaddw     xmm15, xmm0, xmmword ptr [r12 + 276]
    vpxor       xmm13, xmm13, xmm13
    vpxor       xmm14, xmm14, xmm14

    lea         r10, [rbx + 64]
    lea         r11, [r12 + 4]
    Q4K_SUBBLOCK 0, 0x00
    add         r10, 128
    add         r11, 64
    Q4K_SUBBLOCK 1, 0x55
    add         r10, 128
    add         r11, 64
    Q4K_SUBBLOCK 2, 0xAA
    add         r10, 128
    add         r11, 64
    Q4K_SUBBLOCK 3, 0xFF

    vbroadcastss xmm4, dword ptr [r12 + 0] /* a.d */
    vmovq       xmm5, qword ptr [rbx + 0]  /* b.d */
    vcvtph2ps   xmm5, xmm5
    vmulps      xmm5, xmm5, xmm4
    vcvtdq2ps   xmm6, xmm13
    vfmaddps    \acc_reg, xmm6, xmm5, \acc_reg

    vmovq       xmm5, qword ptr [rbx + 8]  /* b.dmin */
    vcvtph2ps   xmm5, xmm5
    vmulps      xmm5, xmm5, xmm4
    vcvtdq2ps   xmm6, xmm14
    vfmaddps    \min_reg, xmm6, xmm5, \min_reg
.endm

.macro Q4K_4X4_BODY
    shr         edi, 8                   /* nb = n >> 8 */
    test        edi, edi
    jz          9f
    shr         edx, 2                   /* groups = nc >> 2 */
    test        edx, edx
    jz          9f

    imul        rcx, rdi, BLOCK_Q4_KX4_SIZE
    vmovdqa     xmm12, xmmword ptr [rip + bdver2_m15]

1:  /* group loop */
    cmp         rdx, 1
    jbe         2f
    prefetchnta [rbx + rcx]
2:
    vxorps      xmm8,  xmm8,  xmm8
    vxorps      xmm9,  xmm9,  xmm9
    vxorps      xmm10, xmm10, xmm10
    vxorps      xmm11, xmm11, xmm11
    mov         r12, rsi                 /* a = vy */
    lea         rdi, [rbx + rcx - BLOCK_Q4_KX4_SIZE]
    lea         rax, [rbx + rcx]
    cmp         rbx, rdi
    jae         4f

3:  /* 2x unrolled block loop */
    prefetchnta [rbx + BLOCK_Q4_KX4_SIZE]
    prefetchnta [rbx + BLOCK_Q4_KX4_SIZE + 256]
    Q4K_BLOCK   xmm8, xmm9
    add         rbx, BLOCK_Q4_KX4_SIZE
    add         r12, BLOCK_Q8_K_SIZE
    prefetchnta [rbx + BLOCK_Q4_KX4_SIZE]
    prefetchnta [rbx + BLOCK_Q4_KX4_SIZE + 256]
    Q4K_BLOCK   xmm10, xmm11
    add         rbx, BLOCK_Q4_KX4_SIZE
    add         r12, BLOCK_Q8_K_SIZE
    cmp         rbx, rdi
    jb          3b

4:  /* tail block */
    cmp         rbx, rax
    jae         5f
    Q4K_BLOCK   xmm8, xmm9
    add         rbx, BLOCK_Q4_KX4_SIZE

5:
    vaddps      xmm8, xmm8, xmm10
    vaddps      xmm9, xmm9, xmm11
    vsubps      xmm8, xmm8, xmm9
    vmovups     xmmword ptr [r9], xmm8
    add         r9, 16
    dec         rdx
    jnz         1b
9:
.endm

/* ============================================================================
 * ggml_gemv_q4_K_4x4_bdver2_asm
 * ============================================================================ */
.globl ggml_gemv_q4_K_4x4_bdver2_asm
#if !defined(_WIN32)
.type ggml_gemv_q4_K_4x4_bdver2_asm, @function
#endif
ggml_gemv_q4_K_4x4_bdver2_asm:
    push        rbx
    push        r12
#if defined(_WIN32)
    push        rsi
    push        rdi
    sub         rsp, 168
    vmovaps     xmmword ptr [rsp +   0], xmm6
    vmovaps     xmmword ptr [rsp +  16], xmm7
    vmovaps     xmmword ptr [rsp +  32], xmm8
    vmovaps     xmmword ptr [rsp +  48], xmm9
    vmovaps     xmmword ptr [rsp +  64], xmm10
    vmovaps     xmmword ptr [rsp +  80], xmm11
    vmovaps     xmmword ptr [rsp +  96], xmm12
    vmovaps     xmmword ptr [rsp + 112], xmm13
    vmovaps     xmmword ptr [rsp + 128], xmm14
    vmovaps     xmmword ptr [rsp + 144], xmm15

    mov         edi, ecx                   /* n */
    mov         rbx, r9                    /* vx */
    mov         rsi, qword ptr [rsp + 240] /* vy = [rsp + 168 + 32 + 40] */
    mov         r9, rdx                    /* s */
    mov         edx, dword ptr [rsp + 256] /* nc = [rsp + 168 + 32 + 56] */

    Q4K_4X4_BODY

    vmovaps     xmm6,  xmmword ptr [rsp +   0]
    vmovaps     xmm7,  xmmword ptr [rsp +  16]
    vmovaps     xmm8,  xmmword ptr [rsp +  32]
    vmovaps     xmm9,  xmmword ptr [rsp +  48]
    vmovaps     xmm10, xmmword ptr [rsp +  64]
    vmovaps     xmm11, xmmword ptr [rsp +  80]
    vmovaps     xmm12, xmmword ptr [rsp +  96]
    vmovaps     xmm13, xmmword ptr [rsp + 112]
    vmovaps     xmm14, xmmword ptr [rsp + 128]
    vmovaps     xmm15, xmmword ptr [rsp + 144]
    add         rsp, 168
    pop         rdi
    pop         rsi
#else
    mov         rbx, rcx                   /* vx */
    mov         r9, rsi                    /* s */
    mov         rsi, r8                    /* vy */
    mov         edx, dword ptr [rsp + 24]  /* nc = [rsp + 16 (2 pushes) + 8] */

    Q4K_4X4_BODY
#endif
    pop         r12
    pop         rbx
    ret
#if !defined(_WIN32)
.size ggml_gemv_q4_K_4x4_bdver2_asm, .-ggml_gemv_q4_K_4x4_bdver2_asm
.section .note.GNU-stack,"",@progbits
#endif
