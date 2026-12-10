#pragma once
#include "common.h"

// kernels_gemm_i8.hip
void launch_gemm_i8_bf16(
    const int8_t* X, const float* x_scale,
    const int8_t* W_packed, const float* w_scale,
    uint16_t* C, int M, int N, int K, hipStream_t st = 0);

void launch_gemm_i8_gate_resid(
    const int8_t* X, const float* x_scale,
    const int8_t* W_packed, const float* w_scale,
    uint16_t* Resid, const float* gate, int M, int N, int K, hipStream_t st = 0);

void launch_gemm_i8_split_qkv(
    const int8_t* X, const float* x_scale,
    const int8_t* W_qkv_packed, const float* w_qkv_scale,
    uint16_t* Q, uint16_t* K_dst, uint16_t* V_dst,
    int M, int D, int K, int kv_stride_rows = 0, int kv_row_off = 0, hipStream_t st = 0);

void launch_gemm_i8_swiglu(
    const int8_t* X, const float* x_scale,
    const int8_t* W_gu_packed, const float* w_gu_scale,
    uint16_t* Out, int M, int N_half, int K, hipStream_t st = 0);

void launch_gemm_i8_f32(
    const int8_t* X, const float* x_scale,
    const int8_t* W_packed, const float* w_scale,
    float* C, int M, int N, int K, bool add_resid, hipStream_t st = 0, float* splitk_buf = nullptr);

// kernels_gemm_i4.hip (Native RDNA 3.5 v_wmma_i32_16x16x16_iu4 W4A4 + optional SVDQuant r=32)
void launch_adaln_convrot256_quant_i4(
    const uint16_t* X, const float* scale, const float* smooth_scale,
    uint8_t* X_pk, float* X_sc, uint16_t* X_smooth_bf16,
    int M, float eps, int group_size = 128, hipStream_t st = 0);

void launch_convrot256_quant_i4_bf16(
    const uint16_t* X, const float* smooth_scale,
    uint8_t* X_pk, float* X_sc, uint16_t* X_smooth_bf16,
    int M, int K, int group_size = 128, hipStream_t st = 0);

void launch_svdquant_lora_down_r32(
    const uint16_t* X_bf16, const uint16_t* L_up, uint16_t* T_out,
    int M, int K, hipStream_t st = 0);

void launch_gemm_i4_split_qkv(
    const uint8_t* X_pk, const float* X_sc,
    const uint8_t* W_pk, const float* W_sc,
    const uint16_t* T_lora, const uint16_t* L_down,
    uint16_t* Q, uint16_t* K_dst, uint16_t* V_dst,
    int M, int D, int K, int group_size = 128, int kv_stride_rows = 0, int kv_row_off = 0, hipStream_t st = 0);

void launch_gemm_i4_gate_resid(
    const uint8_t* X_pk, const float* X_sc,
    const uint8_t* W_pk, const float* W_sc,
    const uint16_t* T_lora, const uint16_t* L_down,
    uint16_t* Resid, const float* gate,
    int M, int N, int K, int group_size = 128, hipStream_t st = 0);

void launch_gemm_i4_swiglu(
    const uint8_t* X_pk, const float* X_sc,
    const uint8_t* W_gu_pk, const float* W_gu_sc,
    const uint16_t* T_lora, const uint16_t* L_down,
    uint16_t* Out, int M, int N_half, int K, int group_size = 128, hipStream_t st = 0);

// kernels_fa_bf16.hip
void launch_fa_dit_bf16(
    const uint16_t* Q, const uint16_t* K, const uint16_t* V, uint16_t* O,
    int Sq, int Sk, int H, int D, bool causal, int variant = 0, bool head_major = false, hipStream_t st = 0);

// kernels_fa_i4.hip (Native RDNA 3.5 v_wmma_i32_16x16x16_iu4 FlashAttention: mode 1=A4W4-QK+BF16-PV, 2=A4W4-Full)
void launch_fa_dit_i4(
    const uint16_t* Q, const uint16_t* K, const uint16_t* V, uint16_t* O,
    uint8_t* d_q4, float* d_q_sc,
    uint8_t* d_k4, float* d_k_sc,
    uint8_t* d_v4, float* d_v_sc,
    float* d_k_partial, float* d_k_mean,
    int Sq, int Sk, int H, int mode, hipStream_t st = 0);

void launch_fa_te_gqa_causal_f32(
    const float* Q, const float* K, const float* V, float* O,
    int S, int Hq, int Hkv, hipStream_t st = 0);

// kernels_glue.hip
void launch_dit_txt_norm(const float* x, const float* weight, uint16_t* out, int rows, float eps, hipStream_t st = 0);
void launch_dit_gelu(uint16_t* x, int count, hipStream_t st = 0);

void launch_adaln_convrot256_quant_i8(
    const uint16_t* X, const float* scale, int8_t* X_q8, float* x_scale,
    int M, float eps, hipStream_t st = 0);

void launch_convrot256_quant_i8_bf16(
    const uint16_t* X, int8_t* X_q8, float* x_scale,
    int M, int K, hipStream_t st = 0);

void launch_rms_rope_qk_dit(
    uint16_t* Q, uint16_t* K, const float* nq, const float* nk,
    const float* rcos, const float* rsin, int M, int H, float eps,
    int k_stride_rows = 0, int k_row_off = 0, hipStream_t st = 0);

void launch_copy_prefix_kv_headmajor(
    const uint16_t* pfx_k, const uint16_t* pfx_v,
    uint16_t* k_full, uint16_t* v_full,
    int H, int S_prefix, int Sk, hipStream_t st = 0);

void launch_dit_img_in(
    const float* latent_nchw, const uint16_t* W, uint16_t* Out, int M, hipStream_t st = 0);

void launch_dit_last_adaln_proj_out(
    const uint16_t* X, const float* scale, const uint16_t* W, float* Out_nchw,
    int M, float eps, hipStream_t st = 0);

void launch_te_embed(
    const int32_t* tok_ids, const int8_t* emb_w, const float* emb_scale,
    float* Out, int S, hipStream_t st = 0);

void launch_te_rmsnorm_convrot_q8(
    const float* X, const float* weight, int8_t* X_q8, float* x_scale,
    int S, float eps, hipStream_t st = 0);

void launch_te_convrot_q8_f32(
    const float* X, int8_t* X_q8, float* x_scale,
    int S, int K, bool do_swiglu, hipStream_t st = 0);

void launch_te_qkv_rmsnorm_rope(
    const float* QKV, const float* qn, const float* kn,
    float* Q, float* K, float* V, int S, float eps, float theta, hipStream_t st = 0);

void launch_euler_step(float* x, const float* v, float dt, int N, hipStream_t st = 0);

// kernels_vae.hip
void launch_vae_rmsnorm(
    const uint16_t* X, const float* gamma, uint16_t* Out,
    int M, int C, bool do_silu, hipStream_t st = 0);

void launch_vae_dupup_add(
    uint16_t* Out, const uint16_t* X,
    int H_in, int W_in, int C_in, int C_out, int mode, hipStream_t st = 0);

void launch_vae_conv3x3_144(
    const uint16_t* X, const uint16_t* W_packed, const float* bias,
    const uint16_t* Resid, uint16_t* Out,
    int H_in, int W_in, int C_in, int C_out, bool up2x, bool add_resid, hipStream_t st = 0);

void launch_vae_conv_up2x_2x2_144(
    const uint16_t* X, const uint16_t* W_up2x_packed, const float* bias, uint16_t* Out,
    int H_in, int W_in, int C_in, int C_out, hipStream_t st = 0);

void launch_vae_conv3x3_wino2x2_144(
    const uint16_t* X, const uint16_t* W_wino_packed, const float* bias,
    const uint16_t* Resid, uint16_t* Out,
    uint16_t* d_wino_v, uint16_t* d_wino_m,
    int H, int W, int C_in, int C_out, bool add_resid, hipStream_t st = 0);

void launch_vae_conv3x3_gen(
    const uint16_t* X, const uint16_t* W_packed, const float* bias, uint16_t* Out,
    int H, int W, int C_in, int C_out, hipStream_t st = 0);

void launch_vae_head_conv3x3_144to4(
    const uint16_t* X, const uint16_t* W_head_9x4x144, const float* bias, uint16_t* Out,
    int H, int W, hipStream_t st = 0);

void launch_gemm_bf16(
    const uint16_t* A, const uint16_t* B, const float* bias, const uint16_t* Resid, uint16_t* C,
    int M, int N, int K, float alpha, bool b_is_kn, bool has_bias, bool add_resid, hipStream_t st = 0);

void launch_vae_row_softmax(uint16_t* Mat, int S, hipStream_t st = 0);

void launch_vae_nchw_to_nhwc(
    const float* src, const float* mean, const float* std_v, uint16_t* dst,
    int M, int C, hipStream_t st = 0);

void launch_vae_split_qkv(
    const uint16_t* QKV, uint16_t* Q, uint16_t* K, uint16_t* V,
    int M, int C, hipStream_t st = 0);

void launch_vae_postprocess_rgba(
    const uint16_t* X, float* out_f, uint8_t* out_u8,
    int H, int W, hipStream_t st = 0);
