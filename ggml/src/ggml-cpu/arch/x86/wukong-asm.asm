; ============================================================================
; wukong-asm.asm — experimental NASM Q8_0 CPU_REPACK microkernels
;
; This file is built only when GGML_WUKONG_ASM=ON. It consumes the existing
; block_q8_0x4 CPU_REPACK layout; it does not define a new weight format.
;
; Shared mathematical body + ABI entry points:
;   Win64:  rcx=n, rdx=s, r8=bs, r9=vx, [rsp+40]=vy, [rsp+48]=nr, [rsp+56]=nc
;   SysV:   rdi=n, rsi=s, rdx=bs, rcx=vx, r8=vy, r9d=nr, [rsp+8]=nc
;
; Internal body registers:
;   rcx = weight stride bytes (nb * sizeof(block_q8_0x4))
;   rdx = number of 4-column groups (nc / 4)
;   r9  = float output
;   r10 = current weight group
;   r11 = activation blocks
;   rax = weight byte offset
;   r8  = activation byte offset
;
; All integer dot products are exact signed int8. The abs/sign AVX2 path is
; corrected for the -128 * negative-x case, matching the C++ kernel. No
; floating-point reassociation beyond the existing per-block FP32 scale order.
; ============================================================================

bits 64
default rel

%define BLOCK_Q8_0_SIZE 34
%define BLOCK_Q8_0X4_SIZE 136

section .text

%ifndef WUKONG_VNNI
%define WUKONG_VNNI 0
%endif

%macro DOT_Q 2
    ; ymm0 = int32 accumulator, ymm1 = packed weights, ymm2 = activation
    ; %1 = q index, %2 = block length (4 or 8)
    vmovdqu ymm1, [r10 + rax + 8 + %1 * 32]
%if %2 == 8
    vpbroadcastq ymm2, qword [r11 + r8 + 2 + %1 * 8]
%else
    vpbroadcastd xmm2, dword [r11 + r8 + 2 + %1 * 8]
    vpbroadcastd xmm3, dword [r11 + r8 + 2 + %1 * 8 + 4]
    vinserti128 ymm2, ymm2, xmm3, 1
%endif
%if WUKONG_VNNI
    ; vpdpbusd is unsigned*signed; abs/sign makes the operands compatible.
    vpsignb ymm3, ymm1, ymm1
    vpsignb ymm4, ymm2, ymm1
    vpdpbusd ymm0, ymm3, ymm4
%else
    vpsignb ymm3, ymm1, ymm1
    vpsignb ymm4, ymm2, ymm1
    vpmaddubsw ymm5, ymm3, ymm4
    vpmaddwd ymm5, ymm5, ymm6
    vpaddd ymm0, ymm0, ymm5
%endif
    ; Correct x < 0, y == -128: the sign trick cannot represent +128.
    vpcmpeqb ymm5, ymm2, ymm9
    vpcmpgtb ymm10, ymm8, ymm1
    vpand ymm5, ymm5, ymm10
    vptest ymm5, ymm5
    jz %%skip
    vpand ymm10, ymm3, ymm5
    vpmaddubsw ymm10, ymm10, ymm7
    vpmaddwd ymm10, ymm10, ymm6
    vpslld ymm10, ymm10, 8
    vpaddd ymm0, ymm0, ymm10
%%skip:
%endmacro

%macro GEMV_BODY 1
    ; rcx = weight stride, rdx = groups, r9 = output, r10 = weights,
    ; r11 = activation blocks
    vpxor ymm8, ymm8, ymm8
    vpbroadcastb ymm9, byte [rel minus128]
    vpbroadcastw ymm6, word [rel ones16]
    vpbroadcastb ymm7, byte [rel one8]
%if %1 == 8
    vmovdqa ymm12, [rel fold_index]
%endif

    test rdx, rdx
    jz %%done
%%group:
    vxorps xmm11, xmm11, xmm11       ; float sum for this 4-column group
    xor eax, eax                     ; weight byte offset
    xor r8d, r8d                     ; activation byte offset

%%block:
    vpxor ymm0, ymm0, ymm0
    DOT_Q 0, %1
    DOT_Q 1, %1
    DOT_Q 2, %1
    DOT_Q 3, %1

%if %1 == 8
    vpshufd ymm5, ymm0, 0xB1
    vpaddd ymm5, ymm0, ymm5
    vpermd ymm0, ymm12, ymm5
%else
    vextracti128 xmm5, ymm0, 1
    vpaddd xmm0, xmm0, xmm5
%endif

    vcvtph2ps xmm4, qword [r10 + rax]
    vcvtph2ps xmm5, qword [r11 + r8]
    vpermilps xmm5, xmm5, 0
    vmulps xmm4, xmm4, xmm5
    vcvtdq2ps xmm3, xmm0
    vfmadd231ps xmm11, xmm3, xmm4

    add rax, BLOCK_Q8_0X4_SIZE
    add r8, BLOCK_Q8_0_SIZE
    cmp rax, rcx
    jb %%block

    vmovups [r9], xmm11
    add r9, 16
    add r10, rcx
    dec rdx
    jnz %%group
%%done:
%endmacro

; ----------------------------------------------------------------------------
; Win64 entry points
; ----------------------------------------------------------------------------
%ifidn __OUTPUT_FORMAT__, win64
global ggml_gemv_q8_0_4x4_asm
global ggml_gemv_q8_0_4x8_asm

ggml_gemv_q8_0_4x4_asm:
    mov r10, r9                      ; vx (4th arg)
    mov r11, [rsp + 40]              ; vy (5th arg, 0x28)
    mov r8, rcx                      ; n
    mov r9, rdx                      ; s
    mov edx, dword [rsp + 56]          ; nc (7th arg, int32)
    shr r8, 5
    imul rcx, r8, BLOCK_Q8_0X4_SIZE
    shr rdx, 2
    GEMV_BODY 4
    ret

ggml_gemv_q8_0_4x8_asm:
    mov r10, r9
    mov r11, [rsp + 40]
    mov r8, rcx
    mov r9, rdx
    mov edx, dword [rsp + 56]
    shr r8, 5
    imul rcx, r8, BLOCK_Q8_0X4_SIZE
    shr rdx, 2
    GEMV_BODY 8
    ret
%endif

; ----------------------------------------------------------------------------
; System V entry points (Linux/macOS NASM ELF/Mach-O)
; ----------------------------------------------------------------------------
%ifidn __OUTPUT_FORMAT__, elf64
global ggml_gemv_q8_0_4x4_asm
global ggml_gemv_q8_0_4x8_asm

ggml_gemv_q8_0_4x4_asm:
    mov r10, rcx                     ; vx
    mov r11, r8                      ; vy
    mov eax, dword [rsp + 8]               ; nc
    mov r9, rsi                      ; s
    mov rdx, rax
    mov r8, rdi                      ; n
    shr r8, 5
    imul rcx, r8, BLOCK_Q8_0X4_SIZE
    shr rdx, 2
    GEMV_BODY 4
    ret

ggml_gemv_q8_0_4x8_asm:
    mov r10, rcx
    mov r11, r8
    mov eax, dword [rsp + 8]
    mov r9, rsi
    mov rdx, rax
    mov r8, rdi
    shr r8, 5
    imul rcx, r8, BLOCK_Q8_0X4_SIZE
    shr rdx, 2
    GEMV_BODY 8
    ret
%endif

%ifidn __OUTPUT_FORMAT__, macho64
global _ggml_gemv_q8_0_4x4_asm
global _ggml_gemv_q8_0_4x8_asm

_ggml_gemv_q8_0_4x4_asm:
    mov r10, rcx
    mov r11, r8
    mov eax, dword [rsp + 8]
    mov r9, rsi
    mov rdx, rax
    mov r8, rdi
    shr r8, 5
    imul rcx, r8, BLOCK_Q8_0X4_SIZE
    shr rdx, 2
    GEMV_BODY 4
    ret

_ggml_gemv_q8_0_4x8_asm:
    mov r10, rcx
    mov r11, r8
    mov eax, dword [rsp + 8]
    mov r9, rsi
    mov rdx, rax
    mov r8, rdi
    shr r8, 5
    imul rcx, r8, BLOCK_Q8_0X4_SIZE
    shr rdx, 2
    GEMV_BODY 8
    ret
%endif

section .rodata
align 32
fold_index: dd 0, 2, 4, 6, 0, 0, 0, 0
minus128:   db 0x80
one8:       db 1
align 2
ones16:     dw 1
