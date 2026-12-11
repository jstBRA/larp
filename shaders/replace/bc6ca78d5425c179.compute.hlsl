// bc6ca78d5425c179, compute: scattering_transmittance_system:CS_Gather_Classified_1_255b235d_Wrapped
// Native -O3 HLSL replacement written directly from the RDNA2 disassembly and translated DXIL IR.
//
// Interface (matches the translated console compute shader):
//   - User data b0, space0 (8 dwords): ud1.x = table0 (byte offset * 8),
//     ud1.y = table1 (byte offset * 8), ud1.w = Other(260) group_base for split 1D dispatches
//   - Host descriptor table t252, space1 (slot table) and t253 (raw-view shifts), space1
//   - Static samplers s0..s5 (SamplerState) and s6 (SamplerComparisonState) in space0
//   - [WaveSize(32)] [numthreads(8, 4, 1)]: one 8x4 pixel tile per 32-lane wave (zero groupshared/barriers)
//
// Phased uniform & register-pressure architecture:
//   - Zero groupshared / zero barriers: a 32-thread CTA is a single wave, so all t252 and CBV/raw-SRV
//     loads are wave-uniform (L1 constant-cache broadcast into uniform registers, zero LDS overhead).
//   - Phase 1 (setup): decodes tile pixel, 3x3 third-res max depth, view ray, near-plane bitmask start
//     distance, two-sphere atmosphere/planet clip, blue-noise jitter, and split depth; all setup
//     constants and texture handles retire before the raymarch loop.
//   - Phase 2 (view phase precompute): Rayleigh, Cornette-Shanks Mie, HG, and rainbow LUT; inputs retire.
//   - Phase 3 (raymarch loop): 5 core 3D volume handles hoisted; cold subsystems (height fog, 3D bitmask
//     local fog volumes with WaveActiveBitOr, 3D detail noise erosion, cloud shadow, cascaded sun shadow
//     + colored translucent shadow, local 3D GI, radial bounce fade, adaptive SDF step, froxel stores)
//     load their branch-only CBV constants and open their handles on demand. All mul_zs, med3_nan,
//     view-slot clamps, and cascade selections are 100% branchless.
//   - Phase 4 (finalize): froxel tail fill to slice 68, transmittance cutoff remap, far water background
//     composite, split-depth selection, motion vector reprojection (prev ViewProj loaded only here), and
//     all 8 2D UAV stores (including both read-modify-write targets).

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0) {
    uint4 ud0;
    uint4 ud1;
};

ByteAddressBuffer t_views  : register(t252, space1);
ByteAddressBuffer t_shifts : register(t253, space1);

SamplerState           s0 : register(s0, space0); // clamp linear no-mip  (0x0092 / 0x14500000)
SamplerState           s1 : register(s1, space0); // clamp linear mip     (0x0092 / 0x18500000)
SamplerState           s2 : register(s2, space0); // wrap  linear no-mip  (0x0000 / 0x14500000)
SamplerState           s3 : register(s3, space0); // border linear mip    (0x01b6 / 0x18500000)
SamplerState           s4 : register(s4, space0); // wrap  linear mip     (0x0000 / 0x18500000)
SamplerState           s5 : register(s5, space0); // clamp point  no-mip  (0x0092 / 0x14000000)
SamplerComparisonState s6 : register(s6, space0); // clamp linear cmp     (0x3092 / 0x18500000)

static const uint MAX_BYTE_ADDR = 2147483584u;
static const uint MAX_TBUF_ELEM = 134217727u;

// Console PC-relative constant table (78 dwords at 0x3a48: 4-frame blue noise seq + 3D noise cell offsets + padding).
static const uint kCodeTable[78] = {
    0u, 2u, 1u, 3u,
    0u, 0u, 0u, 1056964608u,
    0u, 0u, 0u, 1056964608u,
    0u, 0u, 0u, 1056964608u,
    1056964608u, 1056964608u, 0u, 1056964608u,
    0u, 1056964608u, 0u, 1056964608u,
    1056964608u, 1056964608u, 1056964608u, 1056964608u,
    0u, 0u, 0u, 3212902400u,
    3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u,
    3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u,
    3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u,
    3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u,
    3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u,
    3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u,
    3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u, 3214868480u,
    3214868480u, 3214868480u, 3214868480u, 3214868480u
};

// --- Low-level branchless binding & arithmetic helpers ---

static uint slot_clamp(uint w) {
    return min(w, NULL_SLOT);
}

static ByteAddressBuffer open_cbv_word(uint w, out uint shift) {
    bool in_heap = (w >> 31u) != 0u;
    uint clamped = min(w, NULL_SLOT);
    uint slot    = select(in_heap, HEAP_VIEW_SLOT, clamped);
    shift        = select(in_heap, w << 4u, 0u);
    return ResourceDescriptorHeap[slot];
}

static ByteAddressBuffer open_raw_word(uint w, out uint shift) {
    bool in_heap = (w >> 31u) != 0u;
    uint clamped = min(w, NULL_SLOT);
    uint slot    = select(in_heap, HEAP_VIEW_SLOT, clamped);
    shift        = select(in_heap, w << 4u, t_shifts.Load(min(w, 2097151u) << 2u));
    return ResourceDescriptorHeap[slot];
}

static uint cbv_addr(uint shift, uint off) {
    return min(shift + off, MAX_BYTE_ADDR);
}

static uint raw_addr(uint shift, uint off) {
    uint a = shift + off;
    uint u = (a < shift) ? off : a;
    return min(u, MAX_BYTE_ADDR);
}

// Branchless RDNA2 v_mul_legacy_f32 (0 * Inf/NaN = 0)
static float mul_zs(float a, float b) {
    float p = a * b;
    bool  z = (a == 0.0f) | (b == 0.0f);
    return z ? 0.0f : p;
}

static float3 mul_zs3(float3 a, float3 b) {
    return float3(mul_zs(a.x, b.x), mul_zs(a.y, b.y), mul_zs(a.z, b.z));
}

static float3 mul_zs_s3(float a, float3 b) {
    return float3(mul_zs(a, b.x), mul_zs(a, b.y), mul_zs(a, b.z));
}

// Branchless rcp converting -inf -> +inf (matches v_cmp_class_f32 0x204)
static float rcp_pos_inf(float x) {
    precise float r = 1.0f / x;
    uint bits = asuint(r);
    uint mag  = bits & 0x7fffffffu;
    return (mag == 0x7f800000u) ? asfloat(mag) : r;
}

// Branchless NaN-safe median-of-3 (matches RDNA2 v_med3_f32)
static float med3_nan(float a, float b, float c) {
    float lo  = min(a, b);
    float hi  = max(a, b);
    float mid = max(lo, min(hi, c));
    float mn  = min(lo, c);
    bool any_nan = ((asuint(a) & 0x7fffffffu) > 0x7f800000u) |
                   ((asuint(b) & 0x7fffffffu) > 0x7f800000u) |
                   ((asuint(c) & 0x7fffffffu) > 0x7f800000u);
    return any_nan ? mn : mid;
}

static float frc_r(float x) {
    float f = frac(x);
    return (f >= 1.0f) ? asfloat(0x3f7fffffu) : f;
}

// --- Raymarch sub-helpers ---

static int froxel_slice(float d, float inv_frox_max, float frox_scale68, float frox_k) {
    float dn = saturate(mul_zs(d, inv_frox_max));
    return (int)mul_zs(frox_scale68, log2(mad(dn, frox_k, 1.0f)));
}

struct CsmParams {
    float3 sc0, sc1, sc2, sc3;
    float3 bi0, bi1, bi2, bi3;
    float  limit;
    bool   z_check;
    uint   c0_mask_val;
};

static float csm_metric(float3 p, bool z_check) {
    float m  = max(abs(p.x), abs(p.y));
    float mz = mul_zs(asfloat(0x40a00001u), max(0.0f, abs(p.z - 0.5f) + asfloat(0xbecccccdu)));
    float mm = max(mz, m);
    return z_check ? mm : m;
}

// 100% branchless 4-cascade selection
static void select_cascade(
    CsmParams  csm,
    float3     lp,
    out uint   cid,
    out float2 uv,
    out float  uv_y_raw,
    out float  z_val,
    out float  metric_sel)
{
    float3 p0 = mad(csm.sc0, lp, csm.bi0);
    float  m0 = csm_metric(p0, csm.z_check);
    uint mask = (csm.limit > m0) ? csm.c0_mask_val : 8u;

    float3 p1 = mad(csm.sc1, lp, csm.bi1);
    float  m1 = csm_metric(p1, csm.z_check);
    mask     |= (csm.limit > m1) ? 2u : 0u;

    float3 p2 = mad(csm.sc2, lp, csm.bi2);
    float  m2 = csm_metric(p2, csm.z_check);
    mask     |= (csm.limit > m2) ? 4u : 0u;

    float3 p3 = mad(csm.sc3, lp, csm.bi3);
    float  m3 = csm_metric(p3, csm.z_check);

    cid = firstbitlow(mask);
    bool c1 = (cid == 1u);
    bool c2 = (cid == 2u);
    bool c3 = (cid == 3u);

    float3 p   = c1 ? p1 : p0;
    p          = c2 ? p2 : p;
    p          = c3 ? p3 : p;

    metric_sel = c1 ? m1 : m0;
    metric_sel = c2 ? m2 : metric_sel;
    metric_sel = c3 ? m3 : metric_sel;

    uv_y_raw = (0.5f + float(int(cid))) + p.y;
    uv       = float2(0.5f + p.x, mul_zs(0.25f, uv_y_raw));
    z_val    = p.z;
}

static float3 eval_sun_shadow(
    ByteAddressBuffer cb_260,  uint sh_260,
    ByteAddressBuffer cb_ca0,  uint sh_ca0,
    ByteAddressBuffer raw_120, uint sh_120,
    ByteAddressBuffer raw_t1_0, uint sh_t1_0,
    uint   slot_csm,
    uint   slot_tr_d,
    uint   slot_tr_c,
    uint   slot_mm,
    float3 cam_pos,
    float3 neg_cam,
    float3 pos_world,
    float3 ray_dir,
    float3 ray_n,
    float  t_cur,
    float  step_len,
    float  jitter,
    float  vis_weight)
{
    float3 L0 = asfloat(cb_260.Load3(cbv_addr(sh_260, 0x00u)));
    float3 L1 = asfloat(cb_260.Load3(cbv_addr(sh_260, 0x10u)));
    float3 L2 = asfloat(cb_260.Load3(cbv_addr(sh_260, 0x20u)));

    CsmParams csm;
    csm.sc0         = asfloat(cb_260.Load3(cbv_addr(sh_260, 0x90u)));
    csm.sc1         = asfloat(cb_260.Load3(cbv_addr(sh_260, 0xa0u)));
    csm.sc2         = asfloat(cb_260.Load3(cbv_addr(sh_260, 0xb0u)));
    csm.sc3         = asfloat(cb_260.Load3(cbv_addr(sh_260, 0xc0u)));
    csm.bi0         = asfloat(cb_260.Load3(cbv_addr(sh_260, 0xd0u)));
    csm.bi1         = asfloat(cb_260.Load3(cbv_addr(sh_260, 0xe0u)));
    csm.bi2         = asfloat(cb_260.Load3(cbv_addr(sh_260, 0xf0u)));
    csm.bi3         = asfloat(cb_260.Load3(cbv_addr(sh_260, 0x100u)));
    float pad       = asfloat(cb_260.Load (cbv_addr(sh_260, 0x178u)));
    csm.limit       = 0.5f - (pad + pad);
    csm.z_check     = (cb_260.Load(cbv_addr(sh_260, 0x1c4u)) != 0u);
    csm.c0_mask_val = (raw_120.Load(raw_addr(sh_120, 0x52cu)) == 0x3f800000u) ? 9u : 8u;

    float3 sd0     = asfloat(raw_t1_0.Load3(raw_addr(sh_t1_0, 0x110u)));
    float  max_m2  = asfloat(cb_ca0.Load(cbv_addr(sh_ca0, 0xb24u))) - 2.0f;
    float  sun_cos = mad(ray_n.z, -sd0.z, mad(ray_n.x, -sd0.x, mul_zs(ray_n.y, -sd0.y)));
    float  ang     = mad(mad(sun_cos * sun_cos, asfloat(0xbf32b8b7u), asfloat(0xbf5f66e8u)), sun_cos, asfloat(0x3fc90fdbu));
    float  ang_w   = saturate(mul_zs(asfloat(0x3ea2f983u), -ang) + 1.0f);
    float  dist_w  = saturate(mul_zs(asfloat(0x3d924925u), t_cur - 16.0f));
    float  num_sub = max(1.0f, round(mad(mad(-ang_w, max_m2, -1.0f), dist_w, mad(ang_w, max_m2, 2.0f))));

    float3 lp_mid = float3(
        mad(L2.x, pos_world.z, mad(L1.x, pos_world.y, mul_zs(L0.x, pos_world.x))),
        mad(L2.y, pos_world.z, mad(L1.y, pos_world.y, mul_zs(L0.y, pos_world.x))),
        mad(L2.z, pos_world.z, mad(L1.z, pos_world.y, mul_zs(L0.z, pos_world.x))));

    uint   cid_mid;
    float2 uv_mid;
    float  uy_mid, z_mid, m_mid;
    select_cascade(csm, lp_mid, cid_mid, uv_mid, uy_mid, z_mid, m_mid);

    if (num_sub > 1.0f) {
        float  t_end_s = step_len + t_cur;
        float3 p_s = neg_cam + mad(t_cur,   ray_dir, cam_pos);
        float3 p_e = neg_cam + mad(t_end_s, ray_dir, cam_pos);

        float3 lp_s = float3(
            mad(L2.x, p_s.z, mad(L1.x, p_s.y, mul_zs(L0.x, p_s.x))),
            mad(L2.y, p_s.z, mad(L1.y, p_s.y, mul_zs(L0.y, p_s.x))),
            mad(L2.z, p_s.z, mad(L1.z, p_s.y, mul_zs(L0.z, p_s.x))));
        float3 lp_e = float3(
            mad(L2.x, p_e.z, mad(L1.x, p_e.y, mul_zs(L0.x, p_e.x))),
            mad(L2.y, p_e.z, mad(L1.y, p_e.y, mul_zs(L0.y, p_e.x))),
            mad(L2.z, p_e.z, mad(L1.z, p_e.y, mul_zs(L0.z, p_e.x))));

        float3 lp_d  = lp_e - lp_s;
        float  inv_n = 1.0f / num_sub;
        float  t_a   = mul_zs(jitter, inv_n);
        float  n_off = (jitter - 1.0f) + num_sub;
        float  t_b   = mul_zs(n_off, inv_n);

        float3 lp_a = mad(t_a, lp_d, lp_s);
        float3 lp_b = mad(t_b, lp_d, lp_s);

        uint   cid_a, cid_b;
        float2 uv_a, uv_b;
        float  uy_a, uy_b, z_a, z_b, m_a, m_b;
        select_cascade(csm, lp_a, cid_a, uv_a, uy_a, z_a, m_a);
        select_cascade(csm, lp_b, cid_b, uv_b, uy_b, z_b, m_b);

        bool valid_a = (!((z_a < 0.0f) | (z_a > 1.0f))) & (abs(m_a) <= 0.5f);
        if (!valid_a) return float3(vis_weight, vis_weight, vis_weight);

        Texture2D<float4> tex_tr_d = ResourceDescriptorHeap[slot_tr_d];
        float3 trans_col = float3(1.0f, 1.0f, 1.0f);
        if (tex_tr_d.SampleLevel(s5, uv_mid, 0.0f).x < z_mid) {
            Texture2D<float4> tex_tr_c = ResourceDescriptorHeap[slot_tr_c];
            trans_col = tex_tr_c.SampleLevel(s0, uv_mid, 0.0f).rgb;
        }

        Texture2D<float4> tex_csm = ResourceDescriptorHeap[slot_csm];
        float n_m1   = num_sub - 1.0f;
        float sh_acc = tex_csm.SampleCmpLevelZero(s6, uv_a, z_a);

        if (cid_a == cid_b) {
            if (n_m1 > 1.0f) {
                float inv_nm1 = 1.0f / n_m1;
                float du = uv_b.x - uv_a.x;
                float dv = mul_zs(0.25f, uy_b - uy_a);
                float dz = z_b - z_a;
                for (float k = 1.0f; k < n_m1; k += 1.0f) {
                    float f = mul_zs(k, inv_nm1);
                    sh_acc += tex_csm.SampleCmpLevelZero(s6, float2(mad(f, du, uv_a.x), mad(dv, f, uv_a.y)), mad(f, dz, z_a));
                }
            }
            sh_acc += tex_csm.SampleCmpLevelZero(s6, uv_b, z_b);
        } else {
            if (n_m1 > 1.0f) {
                float inv_nm1   = 1.0f / n_m1;
                float step_frac = mul_zs(n_off - jitter, inv_n);
                float3 dlp = mul_zs_s3(step_frac, lp_d);
                for (float k = 1.0f; k < n_m1; k += 1.0f) {
                    float  f = mul_zs(k, inv_nm1);
                    uint   cid_k;
                    float2 uv_k;
                    float  uy_k, z_k, m_k;
                    select_cascade(csm, mad(f, dlp, lp_a), cid_k, uv_k, uy_k, z_k, m_k);
                    sh_acc += tex_csm.SampleCmpLevelZero(s6, uv_k, z_k);
                }
            }
            sh_acc += tex_csm.SampleCmpLevelZero(s6, uv_b, z_b);
        }

        return mul_zs_s3(mul_zs(sh_acc, inv_n), trans_col);
    }

    // Single-tap shadow with min/max depth culling
    bool valid_mid = (!((z_mid < 0.0f) | (z_mid > 1.0f))) & (abs(m_mid) <= 0.5f);
    if (!valid_mid) return float3(vis_weight, vis_weight, vis_weight);

    Texture2D<float4> tex_mm = ResourceDescriptorHeap[slot_mm];
    float2 mm_d = tex_mm.SampleLevel(s5, uv_mid, 0.0f).xy;
    if (!(z_mid <= mm_d.y)) return float3(0.0f, 0.0f, 0.0f);

    Texture2D<float4> tex_tr_d = ResourceDescriptorHeap[slot_tr_d];
    float3 trans_col = float3(1.0f, 1.0f, 1.0f);
    if (tex_tr_d.SampleLevel(s5, uv_mid, 0.0f).x < z_mid) {
        Texture2D<float4> tex_tr_c = ResourceDescriptorHeap[slot_tr_c];
        trans_col = tex_tr_c.SampleLevel(s0, uv_mid, 0.0f).rgb;
    }

    if (z_mid >= mm_d.x) {
        Texture2D<float4> tex_csm = ResourceDescriptorHeap[slot_csm];
        float sh = tex_csm.SampleCmpLevelZero(s6, uv_mid, z_mid);
        return mul_zs_s3(sh, trans_col);
    }
    return trans_col;
}

static void eval_fog_volumes(
    ByteAddressBuffer cb_c80, uint sh_c80,
    uint   slot_grid,
    uint   slot_col,
    uint   slot_noi,
    uint2  grid_xy,
    float  grid_zn,
    float3 pos_world,
    inout float3 base_sca,
    inout float3 fog_sca,
    inout float3 sigma_t,
    inout float3 vol_sca_add,
    inout float3 fog_phase_w,
    inout float2 fog_detail_p,
    inout float  detail_scale,
    inout float  phase_g_acc,
    inout float  weight_tot,
    inout float  weight_vis,
    inout float  vol_tint_w)
{
    Texture3D<uint4> tex_grid = ResourceDescriptorHeap[slot_grid];
    uint z_slice  = (uint)mul_zs(32.0f, grid_zn);
    uint z_base   = z_slice * 6u;
    uint summary  = tex_grid.Load(int4(grid_xy.x, grid_xy.y, z_base + 5u, 0)).x;
    uint wave_sum = WaveActiveBitOr(summary);
    if (wave_sum == 0u) return;

    uint w_lo = firstbitlow(wave_sum);
    uint w_hi = firstbithigh(wave_sum);
    if (w_lo > w_hi) return;

    Buffer<float4>    buf_col = ResourceDescriptorHeap[slot_col];
    Texture3D<float4> tex_noi = ResourceDescriptorHeap[slot_noi];

    for (uint w = w_lo; w <= w_hi; ++w) {
        uint word_lane = tex_grid.Load(int4(grid_xy.x, grid_xy.y, z_base + w, 0)).x;
        uint wave_word = WaveActiveBitOr(word_lane);
        while (wave_word != 0u) {
            uint bit = firstbitlow(wave_word);
            wave_word ^= (1u << bit);
            uint vidx = (w << 5u) + bit;

            float3 col_sca = buf_col.Load(min(vidx << 1u,        MAX_TBUF_ELEM)).rgb;
            float3 col_ext = buf_col.Load(min((vidx << 1u) | 1u, MAX_TBUF_ELEM)).rgb;

            uint  rbase = vidx * 9u;
            uint4 row2  = cb_c80.Load4(cbv_addr(sh_c80, (rbase + 2u)  << 4u));
            uint4 row3  = cb_c80.Load4(cbv_addr(sh_c80, (rbase + 3u)  << 4u));
            uint4 row7  = cb_c80.Load4(cbv_addr(sh_c80, (rbase + 7u)  << 4u));
            uint4 row8  = cb_c80.Load4(cbv_addr(sh_c80, (rbase + 8u)  << 4u));
            uint4 row9  = cb_c80.Load4(cbv_addr(sh_c80, (rbase + 9u)  << 4u));
            uint4 row10 = cb_c80.Load4(cbv_addr(sh_c80, (rbase + 10u) << 4u));

            float3 dp = pos_world - asfloat(row2.xyz);
            float3 r7 = asfloat(row7.xyz);
            float3 r8 = asfloat(row8.xyz);
            float3 r9 = asfloat(row9.xyz);
            float lx = mad(r9.x, dp.z, mad(r8.x, dp.y, mul_zs(r7.x, dp.x)));
            float ly = mad(r9.y, dp.z, mad(r8.y, dp.y, mul_zs(r7.y, dp.x)));
            float lz = mad(r9.z, dp.z, mad(r8.z, dp.y, mul_zs(r7.z, dp.x)));

            float4 r10    = asfloat(row10);
            float k_taper = ((r10.z < 0.0f) | (r10.z > 0.0f)) ? r10.z : asfloat(0x38d1b717u);
            float b_q     = mad(-r10.z, ly, mad(r10.y, lz, 1.0f));
            float qy      = mul_zs(sqrt(mad(k_taper, mul_zs(4.0f, ly), b_q * b_q)) - b_q, 1.0f / (k_taper + k_taper));
            float qz      = mul_zs(lz, 1.0f / mad(qy, r10.z, 1.0f));
            float qx      = mul_zs(lx, 1.0f / mad(r10.x, qz, mad(qy, r10.w, 1.0f)));

            float3 dist3;
            if (((row3.w >> 2u) & 1u) == 1u) {
                dist3 = float3(abs(qx), abs(qy), abs(qz));
            } else {
                float d = sqrt(mad(qx, qx, mad(qz, qz, qy * qy)));
                dist3 = float3(d, d, d);
            }

            float fx = saturate(mad(asfloat(row7.w), -dist3.x, asfloat(row7.w)));
            float fy = saturate(mad(asfloat(row8.w), -dist3.y, asfloat(row8.w)));
            float fz = saturate(mad(asfloat(row9.w), -dist3.z, asfloat(row9.w)));

            float ax = saturate(exp2(mul_zs(f16tof32(row2.w >> 16u), log2(fx))));
            float ay = saturate(exp2(mul_zs(f16tof32(row2.w),        log2(fy))));
            float az = saturate(exp2(mul_zs(f16tof32(row3.w >> 16u), log2(fz))));

            uint  den_u8  = cb_c80.Load(cbv_addr(sh_c80, ((rbase + 6u) << 4u) | 12u)) & 0xffu;
            float shape_w = mul_zs(float(den_u8), mul_zs(mul_zs(mul_zs(asfloat(0x3b808081u), ax), ay), az));

            float n_bias  = f16tof32(row3.y);
            float n_scale = f16tof32(row3.y >> 16u);
            float eff_w   = shape_w;

            uint4 row4 = cb_c80.Load4(cbv_addr(sh_c80, (rbase + 4u) << 4u));
            if (!((n_bias == 0.0f) | (n_scale >= 10000.0f))) {
                float nu   = mad(f16tof32(row4.x >> 16u), qx, f16tof32(row4.x));
                float nv   = mad(f16tof32(row4.w >> 16u), qy, f16tof32(row4.y >> 16u));
                float nw   = mad(f16tof32(row4.w),        qz, f16tof32(row4.y));
                float nval = tex_noi.SampleLevel(s4, float3(nu, nv, nw), 0.0f).x;
                float nf   = saturate(mad(nval, n_scale, n_bias));
                eff_w      = saturate(mul_zs(rcp_pos_inf(nf), (shape_w - 1.0f) + nf));
            }

            uint row5w = cb_c80.Load(cbv_addr(sh_c80, ((rbase + 5u) << 4u) | 12u));

            float3 v_sca = mul_zs_s3(eff_w, col_sca);
            float3 v_ext = mul_zs_s3(eff_w, col_ext);
            float  v_max = max(max(v_sca.r, v_sca.g), v_sca.b);

            float d_vis   = mul_zs(f16tof32(row3.x), v_max);
            float d_g     = mul_zs(f16tof32(row3.z >> 16u), v_max);
            float d_u_mie = mul_zs(mul_zs(asfloat(0x3b808081u), float((row3.z >> 8u) & 0xffu)), v_max);
            float d_w_rnb = mul_zs(mul_zs(asfloat(0x3b808081u), float(row3.z & 0xffu)), v_max);
            float d_det_s = mul_zs(f16tof32(row4.z), v_max);
            float d_det_b = mul_zs(f16tof32(row5w),  v_max);
            float d_det_r = mul_zs(f16tof32(row5w >> 16u), v_max);
            float p_tint  = mul_zs(asfloat(0x3d042108u), float((row3.w >> 3u) & 31u));
            float p_tint2 = mul_zs(asfloat(0x3d042108u), float((row3.w >> 8u) & 31u));

            if ((row3.w & 3u) != 0u) {
                float one_m   = 1.0f - shape_w;
                vol_sca_add   = mul_zs_s3(one_m, vol_sca_add);
                base_sca      = mul_zs_s3(one_m, base_sca);
                fog_phase_w.z = mul_zs(one_m, fog_phase_w.z);

                v_sca   = mul_zs_s3(shape_w, v_sca - fog_sca);
                v_ext   = mul_zs_s3(shape_w, v_ext - sigma_t);
                d_vis   = mul_zs(d_vis   - weight_vis,     shape_w);
                d_g     = mul_zs(d_g     - phase_g_acc,    shape_w);
                d_u_mie = mul_zs(d_u_mie - fog_phase_w.y,  shape_w);
                d_w_rnb = mul_zs(d_w_rnb - fog_phase_w.x,  shape_w);
                d_det_r = mul_zs(d_det_r - fog_detail_p.x, shape_w);
                d_det_b = mul_zs(d_det_b - fog_detail_p.y, shape_w);
                d_det_s = mul_zs(d_det_s - detail_scale,   shape_w);
                v_max   = mul_zs(v_max   - weight_tot,     shape_w);
            }

            fog_sca        += v_sca;
            sigma_t        += v_ext;
            fog_detail_p.y += d_det_b;
            fog_detail_p.x += d_det_r;
            detail_scale   += d_det_s;
            fog_phase_w.y  += d_u_mie;
            fog_phase_w.x  += d_w_rnb;
            weight_vis     += d_vis;
            phase_g_acc    += d_g;
            weight_tot     += v_max;
            vol_tint_w      = mad(mad(p_tint2, vol_tint_w - p_tint, p_tint - vol_tint_w), shape_w, vol_tint_w);
        }
    }
}

[WaveSize(32)]
[numthreads(8, 4, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint t0      = ud1.x;
    uint t1      = ud1.y;
    uint group_x = gid.x + ud1.w;

    // =========================================================================
    // Phase 0: Shared CBV & raw-SRV descriptors (vectorized t252 loads)
    // =========================================================================
    uint2 t0_a0_c0   = t_views.Load2(((t0 + 160u)  >> 5u) << 2u); // 0x0a0, 0x0c0
    uint4 t0_100_160 = t_views.Load4(((t0 + 256u)  >> 5u) << 2u); // 0x100, 0x120, -, 0x160
    uint3 t0_c60_ca0 = t_views.Load3(((t0 + 3168u) >> 5u) << 2u); // 0xc60, 0xc80, 0xca0
    uint3 t1_0_40    = t_views.Load3((t1 >> 5u) << 2u);           // 0x000, 0x020, 0x040
    uint  t1_280     = t_views.Load (((t1 + 640u)  >> 5u) << 2u); // 0x280

    uint sh_c60, sh_c80, sh_ca0, sh_100, sh_120, sh_t1_40, sh_280;
    ByteAddressBuffer cb_c60   = open_cbv_word(t0_c60_ca0.x, sh_c60);
    ByteAddressBuffer cb_c80   = open_cbv_word(t0_c60_ca0.y, sh_c80);
    ByteAddressBuffer cb_ca0   = open_cbv_word(t0_c60_ca0.z, sh_ca0);
    ByteAddressBuffer raw_100  = open_raw_word(t0_100_160.x, sh_100);
    ByteAddressBuffer raw_120  = open_raw_word(t0_100_160.y, sh_120);
    ByteAddressBuffer raw_t1_40 = open_raw_word(t1_0_40.z,   sh_t1_40);
    ByteAddressBuffer cb_280   = open_cbv_word(t1_280,       sh_280);

    // =========================================================================
    // Phase 1: Pixel coords, 3x3 max depth, view ray, near/far bounds & setup
    // =========================================================================
    uint4 r_96c    = cb_ca0.Load4(cbv_addr(sh_ca0, 0x96cu));
    uint has_split = (r_96c.x >> 9u) & 1u;
    uint tile_word;
    {
        uint tile_idx = r_96c.y * r_96c.z + group_x;
        Buffer<float4> tbuf_tiles = ResourceDescriptorHeap[slot_clamp(t1_0_40.y)];
        tile_word = asuint(tbuf_tiles.Load(min(tile_idx, MAX_TBUF_ELEM)).x);
    }

    uint2 pix = uint2(
        ((tile_word << 3u) & 0x7f8u) + gtid.x,
        (((tile_word >> 8u) & 0xffu) << 2u) + gtid.y);
    uint2 cell  = pix / 3u;
    uint2 base3 = cell * 3u;

    uint3 t1_80_c0 = t_views.Load3(((t1 + 128u) >> 5u) << 2u); // 0x080, 0x0a0, 0x0c0

    float far_depth;
    bool  is_froxel_writer;
    uint2 full_pix;
    {
        Texture2D<float4> tex_depth = ResourceDescriptorHeap[slot_clamp(t1_80_c0.y)];
        float2 cinfo = tex_depth.Load(int3(pix, 0)).xy;
        uint subpix  = (uint)cinfo.x;
        far_depth    = cinfo.y;

        float d00 = max(0.0f, tex_depth.Load(int3(base3 + uint2(0u, 0u), 0)).y);
        float d10 = tex_depth.Load(int3(base3 + uint2(1u, 0u), 0)).y;
        float d20 = tex_depth.Load(int3(base3 + uint2(2u, 0u), 0)).y;
        float d01 = tex_depth.Load(int3(base3 + uint2(0u, 1u), 0)).y;
        float d11 = tex_depth.Load(int3(base3 + uint2(1u, 1u), 0)).y;
        float d21 = tex_depth.Load(int3(base3 + uint2(2u, 1u), 0)).y;
        float d02 = tex_depth.Load(int3(base3 + uint2(0u, 2u), 0)).y;
        float d12 = tex_depth.Load(int3(base3 + uint2(1u, 2u), 0)).y;
        float d22 = tex_depth.Load(int3(base3 + uint2(2u, 2u), 0)).y;

        float mx = max(max(d00, d10), d20);
        mx = max(max(mx, d01), d11);
        mx = max(max(mx, d21), d02);
        mx = max(max(mx, d12), d22);
        is_froxel_writer = (far_depth == mx);

        uint fx = pix.x << 1u;
        uint fy = pix.y << 1u;
        full_pix.x = ((subpix == 1u) | (subpix == 2u)) ? (fx | 1u) : fx;
        full_pix.y = ((subpix == 2u) | (subpix == 3u)) ? (fy | 1u) : fy;
    }

    float2 inv_full_res = asfloat(cb_ca0.Load2(cbv_addr(sh_ca0, 0x1b0u)));
    float2 uv    = (float2(full_pix) + 0.5f) * inv_full_res;
    float  ndc_x = mad(uv.x,  2.0f, -1.0f);
    float  ndc_y = mad(uv.y, -2.0f,  1.0f);

    float4 r_t1_08 = asfloat(raw_t1_40.Load4(raw_addr(sh_t1_40, 0x08u)));
    float4 r_t1_18 = asfloat(raw_t1_40.Load4(raw_addr(sh_t1_40, 0x18u)));
    float4 r_t1_28 = asfloat(raw_t1_40.Load4(raw_addr(sh_t1_40, 0x28u)));
    float  far_thresh = asfloat(raw_t1_40.Load(raw_addr(sh_t1_40, 0x38u)));

    float3 ray_dir = float3(
        mad(r_t1_08.z, ndc_x, mad(ndc_y, r_t1_08.w, r_t1_18.x)),
        mad(r_t1_18.y, ndc_x, mad(ndc_y, r_t1_18.z, r_t1_18.w)),
        mad(r_t1_28.x, ndc_x, mad(ndc_y, r_t1_28.y, r_t1_28.z)));

    // Near start distance from tile bitmask + depth gather
    float t_start = 0.0f;
    {
        float2 mask_scale = asfloat(raw_t1_40.Load2(raw_addr(sh_t1_40, 0x44u)));
        uint2  mask_max   = raw_120.Load2(raw_addr(sh_120, 0x384u)) - 1u;
        uint   mx_u       = min((uint)(uv.x * mask_scale.x), mask_max.x);
        uint   my_raw     = (uint)(uv.y * mask_scale.y);
        uint   my_u       = min(my_raw >> 4u, mask_max.y);
        uint   slot_mask  = slot_clamp(t_views.Load(((t0 + 2272u) >> 5u) << 2u)); // 0x8e0
        Texture2D<uint4> tex_mask = ResourceDescriptorHeap[slot_mask];
        if ((tex_mask.Load(int3(mx_u, my_u, 0)).x & (1u << (my_raw & 15u))) != 0u) {
            Texture2D<float4> tex_near = ResourceDescriptorHeap[slot_clamp(t1_80_c0.x)];
            float4 d4   = tex_near.GatherRed(s0, uv);
            float  dmin = min(min(d4.x, d4.y), min(d4.z, d4.w));
            if (dmin > 0.0f) {
                t_start = max(0.0f, mul_zs(r_t1_08.x, 1.0f / ((r_t1_08.y + 1.0f) - dmin)));
            }
        }
    }

    float3 neg_cam   = asfloat(cb_280.Load3(cbv_addr(sh_280, 0xc0u)));
    float3 cam_pos   = float3(0.0f - neg_cam.x, 0.0f - neg_cam.y, 0.0f - neg_cam.z);
    float4 r_frox250 = asfloat(raw_100.Load4(raw_addr(sh_100, 0x250u)));
    float2 center_xy = r_frox250.zw;
    float3 ca0_3e0   = asfloat(cb_ca0.Load3(cbv_addr(sh_ca0, 0x3e0u)));
    float3 ca0_914   = asfloat(cb_ca0.Load3(cbv_addr(sh_ca0, 0x914u)));
    float2 ca0_808   = asfloat(cb_ca0.Load2(cbv_addr(sh_ca0, 0x808u)));
    float4 planet_km = asfloat(cb_c60.Load4(cbv_addr(sh_c60, 0x20u)));

    // Two-sphere atmosphere/planet far clip
    float ray_len2 = mad(ray_dir.z, ray_dir.z, mad(ray_dir.x, ray_dir.x, ray_dir.y * ray_dir.y));
    float t_far;
    {
        float four_a   = mul_zs(4.0f, ray_len2);
        bool  ray_zero = (ray_len2 == 0.0f);
        float R_m      = ca0_914.y;

        float3 o1    = float3(-neg_cam.x - center_xy.x, -neg_cam.y - center_xy.y, R_m + (-neg_cam.z));
        float  r1    = ca0_3e0.y + R_m;
        float  b1    = mad(o1.z, ray_dir.z, mad(o1.x, ray_dir.x, mul_zs(o1.y, ray_dir.y))) * 2.0f;
        float  c1    = (o1.z * o1.z + (o1.y * o1.y + o1.x * o1.x)) - (r1 * r1);
        float  disc1 = mad(b1, b1, -mul_zs(c1, four_a));
        float  s1_lo = -1.0f, s1_hi = -1.0f;
        if (!ray_zero & !(0.0f > disc1)) {
            float sq    = sqrt(disc1);
            float inv2a = 1.0f / (ray_len2 + ray_len2);
            s1_lo = mul_zs(-b1 - sq, inv2a);
            s1_hi = mul_zs(sq - b1,  inv2a);
        }

        float3 cam_km = mul_zs_s3(asfloat(0x3a83126fu), cam_pos);
        float3 o2     = float3(cam_km.x - planet_km.y, cam_km.y - planet_km.z, planet_km.x + (cam_km.z - planet_km.w));
        float  b2     = mad(o2.z, ray_dir.z, mad(o2.x, ray_dir.x, mul_zs(o2.y, ray_dir.y))) * 2.0f;
        float  c2     = (o2.z * o2.z + (o2.y * o2.y + o2.x * o2.x)) - (planet_km.x * planet_km.x);
        float  disc2  = mad(b2, b2, -mul_zs(c2, four_a));
        float  s2_lo  = -1000.0f, s2_hi = -1000.0f;
        if (!ray_zero & !(0.0f > disc2)) {
            float sq    = sqrt(disc2);
            float inv2a = 1.0f / (ray_len2 + ray_len2);
            s2_lo = 1000.0f * mul_zs(-b2 - sq, inv2a);
            s2_hi = 1000.0f * mul_zs(sq - b2,  inv2a);
        }

        bool  use_s2 = (s2_lo > 0.0f) & (s2_hi > 0.0f) & (far_depth > far_thresh);
        float hit_s2 = min(min(far_depth, s2_lo), s2_hi);
        float hit_s1 = ((s1_lo > 0.0f) | (s1_hi > 0.0f)) ? min(far_depth, max(s1_lo, s1_hi)) : 0.0f;
        t_far = min(ca0_808.x, use_s2 ? hit_s2 : hit_s1);
    }

    float4 c80_08  = asfloat(cb_c80.Load4(cbv_addr(sh_c80, 0x08u)));
    uint2  grid_xy = uint2((uint)mul_zs(c80_08.x, uv.x), (uint)mul_zs(c80_08.y, uv.y));

    float jitter;
    float hist_depth;
    float split_depth = asfloat(0xffffffffu);
    {
        int   fidx    = (int)asfloat(cb_ca0.Load(cbv_addr(sh_ca0, 0x4b0u)));
        float bn_off  = mul_zs(0.25f, float(asint(kCodeTable[min(uint(fidx) & 0x3fffffffu, 77u)])));
        uint  slot_bn = slot_clamp(t_views.Load(((t0 + 2400u) >> 5u) << 2u)); // 0x960
        Texture2DArray<float4> tex_bn = ResourceDescriptorHeap[slot_bn];
        jitter = frc_r(bn_off + tex_bn.Load(int4(full_pix.x & 63u, full_pix.y & 63u, 0, 0)).x);

        Texture2D<float4> tex_hist = ResourceDescriptorHeap[slot_clamp(t1_80_c0.z)];
        hist_depth = tex_hist.Load(int3(grid_xy, 0)).x;

        if (has_split != 0u) {
            uint slot_sp = slot_clamp(t_views.Load(((t1 + 256u) >> 5u) << 2u)); // t1+0x100
            Texture2D<float4> tex_sp = ResourceDescriptorHeap[slot_sp];
            split_depth = tex_sp.Load(int3(pix, 0)).x;
            has_split   = (asuint(split_depth) != 0xffffffffu) ? 1u : 0u;
        }
    }

    // =========================================================================
    // Phase 2 & 3: Raymarch accumulators, phase precompute & main march loop
    // =========================================================================
    float3 inscatter      = float3(0.0f, 0.0f, 0.0f);
    float3 transm         = float3(1.0f, 1.0f, 1.0f);
    float3 split_ins      = float3(0.0f, 0.0f, 0.0f);
    float3 split_tr       = float3(1.0f, 1.0f, 1.0f);
    uint   split_hit      = 0u;
    float  weight_dist    = 0.0f;
    float  weight_sum     = 0.0f;
    float  step_count     = 0.0f;
    float  t_avg          = t_start;
    float  t_end          = t_start;
    float  t_froxel_start = 0.0f;
    float  max_ext        = 0.0f;
    float  water_hit      = 0.0f;

    float2 ca0_418 = asfloat(cb_ca0.Load2(cbv_addr(sh_ca0, 0x418u)));
    float  inv_frox_max = 1.0f / asfloat(raw_100.Load(raw_addr(sh_100, 0x240u)));
    float  frox_scale68 = mul_zs(68.0f, r_frox250.x);
    float  frox_k       = r_frox250.y;

    uint2 t1_160_180 = t_views.Load2(((t1 + 352u) >> 5u) << 2u); // t1+0x160, t1+0x180
    uint  slot_rw_tr  = slot_clamp(t1_160_180.x);
    uint  slot_rw_ins = slot_clamp(t1_160_180.y);

    float3 c0_0;
    {
        uint sh_c0;
        ByteAddressBuffer raw_c0 = open_raw_word(t0_a0_c0.y, sh_c0);
        c0_0 = asfloat(raw_c0.Load3(raw_addr(sh_c0, 0x00u)));
    }
    float gi_scale  = c0_0.x;
    float exposure  = c0_0.y;
    float amb_scale = c0_0.z;

    if ((t_start <= t_far) & (ca0_418.x < 1.0f)) {
        // Hoist loop-invariant t252 table loads (vectorized; zero t252 loads inside the loop!)
        uint  slot_t0_280 = slot_clamp(t_views.Load (((t0 + 640u)  >> 5u) << 2u)); // 0x280
        uint2 t0_300_320  = t_views.Load2(((t0 + 768u)  >> 5u) << 2u);             // 0x300, 0x320
        uint  slot_t0_3e0 = slot_clamp(t_views.Load (((t0 + 992u)  >> 5u) << 2u)); // 0x3e0
        uint3 t0_440_480  = t_views.Load3(((t0 + 1088u) >> 5u) << 2u);             // 0x440, 0x460, 0x480
        uint4 t0_500_560  = t_views.Load4(((t0 + 1280u) >> 5u) << 2u);             // 0x500, -, 0x540, 0x560
        uint  slot_t0_640 = slot_clamp(t_views.Load (((t0 + 1600u) >> 5u) << 2u)); // 0x640
        uint2 t0_6a0_6c0  = t_views.Load2(((t0 + 1696u) >> 5u) << 2u);             // 0x6a0, 0x6c0
        uint  slot_t0_740 = slot_clamp(t_views.Load (((t0 + 1856u) >> 5u) << 2u)); // 0x740
        uint4 t0_800_860  = t_views.Load4(((t0 + 2048u) >> 5u) << 2u);             // 0x800, -, 0x840, 0x860
        uint2 t0_9e0_a00  = t_views.Load2(((t0 + 2528u) >> 5u) << 2u);             // 0x9e0, 0xa00
        uint  slot_t0_a60 = slot_clamp(t_views.Load (((t0 + 2656u) >> 5u) << 2u)); // 0xa60
        uint3 t0_ae0_b20  = t_views.Load3(((t0 + 2784u) >> 5u) << 2u);             // 0xae0, -, 0xb20
        uint  slot_t0_b80 = slot_clamp(t_views.Load (((t0 + 2944u) >> 5u) << 2u)); // 0xb80
        uint  w_t1_260    = t_views.Load (((t1 + 608u)  >> 5u) << 2u);             // t1+0x260

        uint sh_160, sh_t1_0, sh_260;
        ByteAddressBuffer raw_160  = open_raw_word(t0_100_160.w, sh_160);
        ByteAddressBuffer raw_t1_0 = open_raw_word(t1_0_40.x,    sh_t1_0);
        ByteAddressBuffer cb_260   = open_cbv_word(w_t1_260,     sh_260);

        uint slot_t0_a0  = slot_clamp(t0_a0_c0.x);
        uint slot_t0_300 = slot_clamp(t0_300_320.x);
        uint slot_t0_320 = slot_clamp(t0_300_320.y);
        uint slot_t0_440 = slot_clamp(t0_440_480.x);
        uint slot_t0_460 = slot_clamp(t0_440_480.y);
        uint slot_t0_480 = slot_clamp(t0_440_480.z);
        uint slot_t0_540 = slot_clamp(t0_500_560.z);
        uint slot_t0_560 = slot_clamp(t0_500_560.w);
        uint slot_t0_6a0 = slot_clamp(t0_6a0_6c0.x);
        uint slot_t0_800 = slot_clamp(t0_800_860.x);
        uint slot_t0_840 = slot_clamp(t0_800_860.z);
        uint slot_t0_860 = slot_clamp(t0_800_860.w);
        uint slot_t0_9e0 = slot_clamp(t0_9e0_a00.x);
        uint slot_t0_b20 = slot_clamp(t0_ae0_b20.z);

        // View-dependent phase precompute (Phase 2)
        float  rlen  = rsqrt(ray_len2);
        float3 ray_n = mul_zs_s3(rlen, ray_dir);

        float inv_grid_z_span;
        {
            Texture2D<float4> tex_zrange = ResourceDescriptorHeap[slot_clamp(t0_6a0_6c0.y)];
            float tz = med3_nan(tex_zrange.Load(int3(grid_xy, 0)).y, r_t1_28.w, c80_08.w);
            inv_grid_z_span = 1.0f / (tz - c80_08.z);
        }

        float3 sun_d = asfloat(cb_ca0.Load3(cbv_addr(sh_ca0, 0x490u)));
        float  cos_t = mad(sun_d.z, ray_n.z, mad(sun_d.x, ray_n.x, mul_zs(sun_d.y, ray_n.y)));
        float  mu    = min(max(cos_t, -1.0f), 1.0f);
        float  amu   = abs(mu);
        float  sq_m  = sqrt(1.0f - amu);
        float  ac_p  = mad(amu, mad(amu, mad(amu, asfloat(0xbc996e30u), asfloat(0x3d981627u)), asfloat(0xbe593484u)), asfloat(0x3fc90da4u));
        float  ac_pos = sq_m * ac_p;
        float  ac_neg = mad(-sq_m, ac_p, asfloat(0x40490fdbu));
        float  ac1    = (!(amu >= 0.0f)) ? ac_neg : ac_pos;
        float  ac2    = (!(0.0f >= mu))  ? ac_neg : ac_pos;
        bool   mu_pos = (mu > 0.0f);

        float3 phase_rainbow;
        {
            float2 ca0_470 = asfloat(cb_ca0.Load2(cbv_addr(sh_ca0, 0x470u)));
            Texture2D<float4> tex_lut = ResourceDescriptorHeap[slot_t0_440];
            float  u1    = mu_pos ? asfloat(0x3ee00000u) : asfloat(0x3f100000u);
            float  v1    = saturate(mul_zs(asfloat(0x403758b4u), ac1));
            float3 lut_c = tex_lut.SampleLevel(s0, float2(u1, v1), 0.0f).rgb;
            phase_rainbow = mul_zs_s3(mu_pos ? ca0_470.x : ca0_470.y, lut_c);
        }

        float two_mu         = mu + mu;
        float one_plus_mu2   = mad(mu, mu, 1.0f);
        float phase_rayleigh = mul_zs(asfloat(0x3d747645u), one_plus_mu2);
        float phase_lut_v2   = saturate(mul_zs(asfloat(0x3ff47645u), asfloat(0xbf060a92u) + ac2));

        float mg        = asfloat(cb_c60.Load(cbv_addr(sh_c60, 0x6cu)));
        float mg2       = mg * mg;
        float mie_num   = mul_zs(mul_zs(asfloat(0x3df47645u), 1.0f - mg2), 1.0f / (2.0f + mg2));
        float mie_den   = exp2(mul_zs(1.5f, log2(mad(-two_mu, mg, 1.0f + mg2))));
        float phase_mie = mul_zs(mul_zs(mie_num, one_plus_mu2), 1.0f / mie_den);

        float4 ca0_a00  = asfloat(cb_ca0.Load4(cbv_addr(sh_ca0, 0xa00u)));
        float  g1       = ca0_a00.x;
        float  g12      = g1 * g1;
        float  hg_den   = exp2(mul_zs(1.5f, log2(mad(-two_mu, g1, 1.0f + g12))));
        float  phase_hg = mul_zs(ca0_a00.y, mul_zs(asfloat(0x3da2f983u), mul_zs(1.0f - g12, 1.0f / hg_den)));

        // Hoist only the 5 core per-step 3D volumes + core uniform constants
        Texture3D<float4> tex_vol_ray = ResourceDescriptorHeap[slot_clamp(t0_ae0_b20.x)];
        Texture3D<float4> tex_vol_mie = ResourceDescriptorHeap[slot_clamp(t0_500_560.x)];
        Texture3D<float4> tex_vol_sca = ResourceDescriptorHeap[slot_clamp(t0_9e0_a00.y)];
        Texture3D<float4> tex_vol_ext = ResourceDescriptorHeap[slot_t0_b80];
        Texture3D<float4> tex_vol_amb = ResourceDescriptorHeap[slot_t0_a60];

        float  inv_ca0_41c = 1.0f / ca0_418.y;
        float3 c60_b4      = asfloat(cb_c60.Load3(cbv_addr(sh_c60, 0xb4u)));
        float2 c60_c0      = asfloat(cb_c60.Load2(cbv_addr(sh_c60, 0xc0u)));
        float3 c60_e0      = asfloat(cb_c60.Load3(cbv_addr(sh_c60, 0xe0u)));
        float  fog_max_z   = asfloat(raw_120.Load(raw_addr(sh_120, 0x6dcu)));
        float  sky_clamp   = asfloat(raw_120.Load(raw_addr(sh_120, 0x4c8u)));
        float4 ca0_a20     = asfloat(cb_ca0.Load4(cbv_addr(sh_ca0, 0xa20u)));
        float3 ca0_a20_rgb = ca0_a20.rgb;
        float  ca0_a20_w   = ca0_a20.w;
        float2 ca0_480     = asfloat(cb_ca0.Load2(cbv_addr(sh_ca0, 0x480u)));
        float  ca0_20c     = asfloat(cb_ca0.Load (cbv_addr(sh_ca0, 0x20cu)));
        float2 det_fade_p  = asfloat(cb_ca0.Load2(cbv_addr(sh_ca0, 0x1f0u)));
        float4 cloud_r0    = asfloat(cb_260.Load4(cbv_addr(sh_260, 0x210u)));
        float4 cloud_r1    = asfloat(cb_260.Load4(cbv_addr(sh_260, 0x220u)));
        float4 cloud_r2    = asfloat(cb_260.Load4(cbv_addr(sh_260, 0x230u)));
        uint   csm_enabled = cb_260.Load(cbv_addr(sh_260, 0x3cu));
        float2 ca0_444     = asfloat(cb_ca0.Load2(cbv_addr(sh_ca0, 0x444u)));
        float2 ca0_b98     = asfloat(cb_ca0.Load2(cbv_addr(sh_ca0, 0xb98u)));
        float2 gi_log      = asfloat(raw_100.Load2(raw_addr(sh_100, 0x400u)));
        float3 probe_xy    = asfloat(raw_100.Load3(raw_addr(sh_100, 0x7ccu)));
        float  ca0_86c     = asfloat(cb_ca0.Load (cbv_addr(sh_ca0, 0x86cu)));
        float3 vol_tint_m1 = asfloat(raw_t1_0.Load3(raw_addr(sh_t1_0, 0x148u))) - 1.0f;
        float3 ms_tint     = asfloat(raw_160.Load3(raw_addr(sh_160, 0x90u)));
        float  sun_int     = asfloat(raw_160.Load (raw_addr(sh_160, 0xf0u)));
        float3 ca0_450     = asfloat(cb_ca0.Load3(cbv_addr(sh_ca0, 0x450u)));
        float2 ca0_948     = asfloat(cb_ca0.Load2(cbv_addr(sh_ca0, 0x948u)));
        float  ca0_a18     = asfloat(cb_ca0.Load (cbv_addr(sh_ca0, 0xa18u)));

        float t_cur       = t_start;
        float t_prev_frox = 0.0f;
        float dt          = asfloat(0x3dcccccdu);
        float step_fade   = ca0_914.x;
        int   iter        = 0;

        for (;;) {
            // 3A: Sample position & planet altitude
            float  step_len     = min(dt, max(asfloat(0x3c23d70au), t_far - t_cur));
            float  t_sample_raw = mad(step_len, jitter, t_cur);
            float  t_sample     = min(t_sample_raw, t_far);
            float3 pos_rel      = mad(t_sample, ray_dir, cam_pos);

            float  R_m      = ca0_914.y;
            float3 d_pl     = float3(pos_rel.x - center_xy.x, pos_rel.y - center_xy.y, R_m + pos_rel.z);
            float  alt_r    = sqrt(mad(d_pl.z, d_pl.z, mad(d_pl.x, d_pl.x, d_pl.y * d_pl.y)));
            float  alt_norm = saturate(mul_zs((alt_r - R_m) - ca0_3e0.x, ca0_3e0.z));

            float  R_km   = planet_km.x;
            float3 pos_km = float3(
                mul_zs(asfloat(0x3a83126fu), pos_rel.x),
                mul_zs(asfloat(0x3a83126fu), pos_rel.y),
                mad(asfloat(0x3a83126fu), pos_rel.z, R_km));
            float r_km = sqrt(mad(pos_km.z, pos_km.z, mad(pos_km.x, pos_km.x, pos_km.y * pos_km.y)));
            if (r_km <= R_km + asfloat(0x3d4ccccdu)) {
                float c60_50_m_R = asfloat(cb_c60.Load(cbv_addr(sh_c60, 0x50u))) - R_km;
                float inv_r      = 1.0f / r_km;
                float alt_cl     = med3_nan(r_km - R_km, asfloat(0x3d4ccccdu), c60_50_m_R);
                float r_new      = R_km + alt_cl;
                pos_km = mul_zs_s3(r_new, mul_zs_s3(inv_r, pos_km));
            }

            // 3B: Five 3D volume lookups + Earth shadow + density curve
            float  vol_z  = sqrt(mul_zs(ca0_808.y, t_sample));
            float3 uvw    = float3(uv, vol_z);
            float3 v_ray  = tex_vol_ray.SampleLevel(s1, uvw, 0.0f).rgb;
            float3 v_mie  = tex_vol_mie.SampleLevel(s1, uvw, 0.0f).rgb;
            float3 v_sca  = tex_vol_sca.SampleLevel(s1, uvw, 0.0f).rgb;
            float3 v_ext  = tex_vol_ext.SampleLevel(s1, uvw, 0.0f).rgb;
            float3 v_amb  = tex_vol_amb.SampleLevel(s1, uvw, 0.0f).rgb;

            float  ps_dot    = mad(sun_d.z, pos_km.z, mad(sun_d.x, pos_km.x, mul_zs(sun_d.y, pos_km.y)));
            float3 perp      = mad(-ps_dot, sun_d, pos_km);
            float  perp_len  = sqrt(mad(perp.z, perp.z, mad(perp.x, perp.x, perp.y * perp.y)));
            float  earth_vis = max((ps_dot > 0.0f) ? 1.0f : 0.0f, saturate((1.0f - R_km) + perp_len));

            float d_u = saturate(mul_zs(c60_e0.x, t_sample));
            float k_c = mul_zs(c60_b4.z, c60_b4.y - d_u);
            float cv_lo = mul_zs(mul_zs(c60_b4.y, d_u), 1.0f / (k_c + d_u));
            float cv_hi = mad(mul_zs(1.0f - c60_b4.y, d_u - 1.0f), 1.0f / ((asfloat(0x3f800008u) - d_u) - k_c), 1.0f);
            float cv    = (d_u < c60_b4.y) ? cv_lo : cv_hi;
            float d_sc  = mul_zs(asfloat(0x38d1b717u), mad(c60_b4.x - 1.0f, saturate(cv), 1.0f));
            float h_lp  = mad(c60_c0.y - c60_c0.x, saturate(mad(alt_r, c60_e0.y, c60_e0.z)), c60_c0.x);
            float vol_scale = mul_zs(d_sc, h_lp);

            float3 sky_dir     = mad(mul_zs_s3(phase_mie, v_mie) + mul_zs_s3(phase_rayleigh, v_ray), earth_vis, v_amb);
            float3 sky_scatter = mul_zs_s3(vol_scale, mul_zs3(ca0_a20_rgb, sky_dir));
            float3 base_sca    = mul_zs_s3(vol_scale, v_sca);
            float3 sigma_t     = mul_zs_s3(vol_scale, v_ext);
            float  base_max    = max(max(base_sca.r, base_sca.g), base_sca.b);
            float  phase_g_acc = mul_zs(ca0_480.x, base_max);

            // 3C: Height fog / water surface layer (cold branch-local CBV loads)
            float3 fog_sca      = float3(0.0f, 0.0f, 0.0f);
            float  fog_max      = 0.0f;
            float3 fog_phase_w  = float3(0.0f, 0.0f, 0.0f);
            float2 fog_detail_p = float2(0.0f, 0.0f);
            float  fog_sky_vis  = 1.0f;

            if (pos_rel.z < fog_max_z) {
                float  ca0_7bc = asfloat(cb_ca0.Load (cbv_addr(sh_ca0, 0x7bcu)));
                float2 ca0_a40 = asfloat(cb_ca0.Load2(cbv_addr(sh_ca0, 0xa40u)));
                float  j_amp   = mul_zs(ca0_7bc, saturate(mad(t_sample, ca0_a40.x, ca0_a40.y)));
                float2 j_off   = float2(0.0f, 0.0f);
                if (j_amp > 0.0f) {
                    float3 ca0_7f0 = asfloat(cb_ca0.Load3(cbv_addr(sh_ca0, 0x7f0u)));
                    float  ca0_a58 = asfloat(cb_ca0.Load (cbv_addr(sh_ca0, 0xa58u)));
                    Texture3D<float4> tex_curl = ResourceDescriptorHeap[slot_t0_300];
                    float2 jr = tex_curl.SampleLevel(s2, mad(ca0_a58, pos_rel, ca0_7f0), 0.0f).xy;
                    j_off = float2(mul_zs(jr.x - 0.5f, j_amp), mul_zs(jr.y - 0.5f, j_amp));
                }

                float2 ca0_210 = asfloat(cb_ca0.Load2(cbv_addr(sh_ca0, 0x210u)));
                float2 ca0_220 = asfloat(cb_ca0.Load2(cbv_addr(sh_ca0, 0x220u)));
                float  inv_a7c = 1.0f / (asfloat(0x33d6bf95u) + asfloat(cb_ca0.Load(cbv_addr(sh_ca0, 0xa7cu))));
                float  ca0_b30 = asfloat(cb_ca0.Load(cbv_addr(sh_ca0, 0xb30u)));

                float3 pj    = float3(j_off.x + pos_rel.x, j_off.y + pos_rel.y, j_off.x + pos_rel.z);
                float2 hm_uv = float2(mad(ca0_210.x, pj.x, ca0_220.x), mad(pj.y, -ca0_210.y, 1.0f - ca0_220.y));
                Texture2D<float4> tex_hm = ResourceDescriptorHeap[slot_t0_320];
                float3 hmap = tex_hm.SampleLevel(s3, hm_uv, 0.0f).xyz;

                fog_sky_vis = (pos_rel.z < (hmap.y - ca0_b30)) ? 0.0f : 1.0f;
                float wh_new = ((hmap.y > 0.0f) & (pj.z < hmap.y)) ? 1.0f : 0.0f;
                water_hit    = (t_cur > far_thresh) ? wh_new : water_hit;

                float fog_den = mul_zs(saturate(mul_zs(hmap.x - pj.z, inv_a7c)), hmap.z);
                if (fog_den > 0.0f) {
                    float3 ca0_330 = asfloat(cb_ca0.Load3(cbv_addr(sh_ca0, 0x330u)));
                    float3 ca0_390 = asfloat(cb_ca0.Load3(cbv_addr(sh_ca0, 0x390u)));
                    float3 ca0_270 = asfloat(cb_ca0.Load3(cbv_addr(sh_ca0, 0x270u)));
                    float2 ca0_2d0 = asfloat(cb_ca0.Load2(cbv_addr(sh_ca0, 0x2d0u)));
                    fog_sca      = mul_zs_s3(fog_den, ca0_330);
                    sigma_t      = mad(ca0_390, fog_den, sigma_t);
                    fog_max      = max(max(fog_sca.r, fog_sca.g), fog_sca.b);
                    fog_phase_w  = mul_zs_s3(fog_max, ca0_270);
                    fog_detail_p = float2(mul_zs(ca0_2d0.x, fog_max), mul_zs(ca0_2d0.y, fog_max));
                }
            }

            // 3D: Local fog volumes via 3D bitmask grid (WaveActiveBitOr)
            float3 pos_world    = neg_cam + pos_rel;
            float  grid_zn      = saturate(mul_zs(t_sample - c80_08.z, inv_grid_z_span));
            float  weight_tot   = fog_max + base_max;
            float  weight_vis   = weight_tot;
            float  detail_scale = mul_zs(ca0_20c, fog_max);
            phase_g_acc         = mad(ca0_480.y, fog_max, phase_g_acc);
            float3 vol_sca_add  = float3(0.0f, 0.0f, 0.0f);
            float  vol_tint_w   = 0.0f;

            if (grid_zn < asfloat(0x3f800001u)) {
                eval_fog_volumes(
                    cb_c80, sh_c80, slot_t0_740, slot_t0_a0, slot_t0_560,
                    grid_xy, grid_zn, pos_world,
                    base_sca, fog_sca, sigma_t, vol_sca_add,
                    fog_phase_w, fog_detail_p, detail_scale,
                    phase_g_acc, weight_tot, weight_vis, vol_tint_w);
            }

            // Normalize weighted fog parameters
            float vis_weight = 1.0f;
            if (weight_tot > 0.0f) {
                float inv_w  = 1.0f / weight_tot;
                phase_g_acc  = mul_zs(inv_w, phase_g_acc);
                vis_weight   = mul_zs(inv_w, weight_vis);
                detail_scale = mul_zs(inv_w, detail_scale);
                fog_detail_p = float2(mul_zs(inv_w, fog_detail_p.x), mul_zs(inv_w, fog_detail_p.y));
                fog_phase_w  = mul_zs_s3(inv_w, fog_phase_w);
            }

            // 3E: Global 3D detail noise erosion (cold branch-local CBV loads)
            float det_fade = saturate(mad(det_fade_p.x, t_cur, det_fade_p.y));
            bool  det_active = (det_fade < 1.0f) &
                               ((fog_detail_p.x < 0.0f) | (fog_detail_p.x > 0.0f)) &
                               ((fog_detail_p.y < 0.0f) | (fog_detail_p.y > 0.0f));
            if (det_active) {
                float  inv_dr  = 1.0f / fog_detail_p.y;
                float2 det_uv  = asfloat(cb_ca0.Load2(cbv_addr(sh_ca0, 0x1e8u)));
                uint2  r_1f8   = cb_ca0.Load2(cbv_addr(sh_ca0, 0x1f8u));
                float3 n_vel   = asfloat(cb_ca0.Load3(cbv_addr(sh_ca0, 0x200u)));
                float  nb      = asfloat(r_1f8.y);
                float  nb_m1   = nb - 1.0f;
                int    ns3     = asint(r_1f8.x) * 3;
                float3 det_k0  = float3(
                    asfloat(kCodeTable[min((uint(ns3 + 0) + 4u) & 0x3fffffffu, 77u)]),
                    asfloat(kCodeTable[min((uint(ns3 + 1) + 4u) & 0x3fffffffu, 77u)]),
                    asfloat(kCodeTable[min((uint(ns3 + 2) + 4u) & 0x3fffffffu, 77u)]));
                float3 det_k1  = float3(
                    asfloat(kCodeTable[min((uint(ns3 + 3) + 4u) & 0x3fffffffu, 77u)]),
                    asfloat(kCodeTable[min((uint(ns3 + 4) + 4u) & 0x3fffffffu, 77u)]),
                    asfloat(kCodeTable[min((uint(ns3 + 5) + 4u) & 0x3fffffffu, 77u)]));

                float3 p_sc   = float3(mul_zs(det_uv.x, pos_rel.x), mul_zs(det_uv.x, pos_rel.y), mul_zs(det_uv.y, pos_rel.z));
                float3 vel_sc = mul_zs_s3(detail_scale, n_vel);
                float3 uv_a   = mad(det_k0, detail_scale, mad(p_sc, 4.0f, -mul_zs_s3(nb,    vel_sc)));
                float3 uv_b   = mad(det_k1, detail_scale, mad(p_sc, 4.0f, -mul_zs_s3(nb_m1, vel_sc)));

                Texture3D<float4> tex_det = ResourceDescriptorHeap[slot_t0_560];
                float na   = tex_det.SampleLevel(s4, uv_a, 0.0f).x;
                float nb_s = tex_det.SampleLevel(s4, uv_b, 0.0f).x;

                float tn  = saturate(mul_zs(mad(nb, nb_s - na, na - fog_detail_p.x), inv_dr));
                float tn2 = tn * tn;
                float smk = -2.0f * tn + 3.0f;
                float dm  = mad(mad(-tn2, smk, 1.0f), det_fade, mul_zs(tn2, smk));
                fog_sca   = mul_zs_s3(dm, fog_sca);
                sigma_t   = mul_zs_s3(dm, sigma_t);
            }

            // 3F: Cloud shadow map
            float cloud_shadow;
            {
                float cu = cloud_r0.w + mad(cloud_r0.z, pos_world.z, mad(cloud_r0.y, pos_world.y, mul_zs(cloud_r0.x, pos_world.x)));
                float cv = cloud_r1.w + mad(cloud_r1.z, pos_world.z, mad(cloud_r1.y, pos_world.y, mul_zs(cloud_r1.x, pos_world.x)));
                float cz = cloud_r2.w + mad(cloud_r2.z, pos_world.z, mad(cloud_r2.y, pos_world.y, mul_zs(cloud_r2.x, pos_world.x)));
                float2 c_ndc  = float2(mad(cu, 2.0f, -1.0f), mad(cv, 2.0f, -1.0f));
                float3 cs_val = float3(0.0f, 0.0f, 0.0f);
                float  cs_edg = 1.0f;
                if (!((abs(c_ndc.x) > 1.0f) | (abs(c_ndc.y) > 1.0f))) {
                    Texture2D<float4> tex_cs = ResourceDescriptorHeap[slot_t0_800];
                    cs_val = tex_cs.SampleLevel(s0, float2(cu, cv), 1.0f).xyz;
                    cs_edg = saturate(mul_zs(10.0f, max(abs(c_ndc.x), abs(c_ndc.y)) + asfloat(0xbf666666u)));
                }
                float c_tau = min(cs_val.z, max(0.0f, mad(cs_val.y, cz, -cs_val.x)));
                float c_tr0 = saturate(exp2(mul_zs(asfloat(0xbfb8aa3bu), c_tau)) + ca0_444.x);
                cloud_shadow = mad(ca0_444.y - c_tr0, cs_edg, c_tr0);
            }

            float shadow_fb = mul_zs(saturate(mad(t_cur, ca0_b98.x, ca0_b98.y)), vis_weight);

            // 3G: Cascaded sun shadow + colored translucent shadow
            float3 sun_shadow = float3(shadow_fb, shadow_fb, shadow_fb);
            if (csm_enabled != 0u) {
                sun_shadow = float3(vis_weight, vis_weight, vis_weight);
                if (t_sample_raw < ca0_a00.z) {
                    sun_shadow = eval_sun_shadow(
                        cb_260, sh_260, cb_ca0, sh_ca0, raw_120, sh_120, raw_t1_0, sh_t1_0,
                        slot_t0_280, slot_t0_640, slot_t0_540, slot_t0_860,
                        cam_pos, neg_cam, pos_world, ray_dir, ray_n, t_cur, step_len, jitter, vis_weight);
                }
            }

            // 3H: Sky/ambient probes, local 3D GI, sun LUT, fog phase, ground bounce & final radiance
            float3 amb_vis;
            float  amb_luma;
            float3 sun_tr;
            {
                float2 p_uv = float2(mad(probe_xy.z, pos_world.x, probe_xy.x), mad(probe_xy.z, pos_world.y, probe_xy.y));
                Texture2DArray<float4> tex_ptop = ResourceDescriptorHeap[slot_t0_3e0];
                Texture2DArray<float4> tex_pbot = ResourceDescriptorHeap[slot_t0_480];
                float3 p_top = tex_ptop.SampleLevel(s0, float3(p_uv, 0.0f), 0.0f).rgb;
                float3 p_bot = tex_pbot.SampleLevel(s0, float3(p_uv, 0.0f), 0.0f).rgb;

                Texture1D<float4> tex_sun = ResourceDescriptorHeap[slot_t0_b20];
                float sun_u = exp2(mul_zs(0.25f, log2(mul_zs(asfloat(0x3903126fu), pos_rel.z))));
                sun_tr = tex_sun.SampleLevel(s0, sun_u, 0.0f).rgb;

                float  h_bl  = saturate(mul_zs(ca0_86c, pos_rel.z));
                float3 bot_s = mul_zs_s3(amb_scale, mul_zs_s3(asfloat(0x3f62dfcfu), p_bot));
                float3 dif_s = mul_zs_s3(amb_scale, mul_zs_s3(asfloat(0x3f62dfcfu), p_top - p_bot));
                float3 amb_b = mad(dif_s, h_bl, bot_s);
                amb_vis      = mul_zs_s3(vis_weight, amb_b);
                amb_luma     = sqrt(mad(amb_vis.b, amb_vis.b, mad(amb_vis.r, amb_vis.r, amb_vis.g * amb_vis.g)));

                float gi_z = mul_zs(gi_log.x, log2(mad(gi_log.y, t_sample_raw, 1.0f)));
                if (gi_z < 1.0f) {
                    float inv_gi_z = 1.0f / float(raw_100.Load(raw_addr(sh_100, 0x3f4u)));
                    float gi_za    = max(0.0f, gi_z - inv_gi_z);
                    float gi_f     = saturate(mul_zs(asfloat(0x419ffffeu), gi_z + asfloat(0xbf733333u)));
                    Texture3D<float4> tex_gi = ResourceDescriptorHeap[slot_t0_9e0];
                    float3 gi_raw  = tex_gi.SampleLevel(s0, float3(uv, gi_za), 0.0f).rgb;
                    float3 gi_sh   = max(0.0f, mul_zs_s3(asfloat(0x3f62dfcfu), gi_raw));
                    float3 gi_mix  = mad(mad(-gi_scale, gi_sh, amb_b), gi_f, mul_zs_s3(gi_scale, gi_sh));
                    amb_vis        = mul_zs_s3(vis_weight, gi_mix);
                }
            }

            float3 sh_blend = mad(ca0_a00.w, sun_shadow - shadow_fb, shadow_fb);
            float3 tint_mul = mad(vol_tint_m1, vol_tint_w, 1.0f);

            float fog_sca_max = max(max(fog_sca.r, fog_sca.g), fog_sca.b);
            float g_eff  = mul_zs(saturate(mul_zs(mad(ca0_948.x, fog_sca_max, -1.0f), -2.0f)), phase_g_acc);
            float hg2_d  = exp2(mul_zs(1.5f, log2(mad(-two_mu, g_eff, mad(g_eff, g_eff, 1.0f)))));
            float fog_hg = mul_zs(asfloat(0x3da2f983u), mul_zs(mad(-g_eff, g_eff, 1.0f), 1.0f / hg2_d));

            float  amb_k        = mul_zs(ca0_a18, fog_sky_vis);
            float3 amb_fog      = mul_zs_s3(amb_k, amb_vis);
            float3 amb_base_vol = mul_zs_s3(ca0_a20_w, amb_fog);

            float3 extra_phase = float3(0.0f, 0.0f, 0.0f);
            if (fog_phase_w.x > 0.0f) {
                Texture2D<float4> tex_lut = ResourceDescriptorHeap[slot_t0_440];
                float3 mp = tex_lut.SampleLevel(s0, float2(mul_zs(0.3125f, fog_phase_w.y), phase_lut_v2), 0.0f).rgb;
                extra_phase = mul_zs_s3(fog_phase_w.x, mp);
            }
            if (fog_phase_w.z > 0.0f) {
                float rb_h = saturate(mul_zs(1.25f, alt_norm));
                extra_phase = mad(mul_zs_s3(fog_phase_w.z, phase_rainbow), rb_h, extra_phase);
            }

            float  cs_hi       = saturate((cloud_shadow - 0.5f) * 2.0f);
            float3 total_phase = mad(cs_hi, extra_phase, fog_hg);
            float3 sun_direct  = mul_zs_s3(sun_int, mul_zs3(mul_zs_s3(cloud_shadow, ca0_450), sun_tr));
            float3 sun_phase   = mul_zs3(sun_direct, total_phase);
            float  ms_k        = mul_zs(mul_zs(mad(0.5f, 1.0f - cloud_shadow, cloud_shadow), phase_hg), amb_luma);
            float3 ms_col      = mul_zs_s3(ms_k, ms_tint);

            // Ground bounce + optional radial smoothstep
            float3 g_rad;
            {
                float3 ca0_880 = asfloat(cb_ca0.Load3(cbv_addr(sh_ca0, 0x880u)));
                float3 ca0_894 = asfloat(cb_ca0.Load3(cbv_addr(sh_ca0, 0x894u)));
                float  inv_8a8 = 1.0f / asfloat(cb_ca0.Load(cbv_addr(sh_ca0, 0x8a8u)));
                float4 ca0_8b0 = asfloat(cb_ca0.Load4(cbv_addr(sh_ca0, 0x8b0u)));
                float4 ca0_8c0 = asfloat(cb_ca0.Load4(cbv_addr(sh_ca0, 0x8c0u)));
                float4 ca0_8d0 = asfloat(cb_ca0.Load4(cbv_addr(sh_ca0, 0x8d0u)));
                float3 ca0_b44 = asfloat(cb_ca0.Load3(cbv_addr(sh_ca0, 0xb44u)));

                float  wp_dist = sqrt(mad(pos_world.z, pos_world.z, mad(pos_world.x, pos_world.x, pos_world.y * pos_world.y)));
                float  g_lod   = max(0.0f, ca0_948.y + (1.0f + log2(mul_zs(pos_rel.z, inv_8a8))));
                float2 g_uv    = float2(mad(ca0_8b0.z, pos_rel.x, ca0_8b0.x), mad(ca0_8b0.w, pos_rel.y, ca0_8b0.y));
                Texture2D<float4> tex_gnd = ResourceDescriptorHeap[slot_t0_840];
                float3 g_tex   = tex_gnd.SampleLevel(s3, g_uv, g_lod).rgb;
                float  g_apow  = exp2(mul_zs(ca0_894.z, log2(saturate(1.0f - mad(ca0_894.y, pos_rel.z, ca0_894.x)))));
                float  g_dw    = mad(ca0_8c0.w - ca0_8c0.z, saturate(mad(wp_dist, ca0_8c0.x, ca0_8c0.y)), ca0_8c0.z);
                float3 g_col   = mul_zs_s3(g_dw, mul_zs_s3(g_apow, mad(ca0_880, g_tex, ca0_b44)));

                float rad_fade = 1.0f;
                if (ca0_8d0.z != -1.0f) {
                    float2 dpr = float2(pos_rel.x - ca0_8d0.x, pos_rel.y - ca0_8d0.y);
                    float  rft = saturate(mul_zs(mad(ca0_8d0.z, sqrt(mad(dpr.x, dpr.x, dpr.y * dpr.y)), -ca0_8d0.w), 1.0f / (1.0f - ca0_8d0.w)));
                    rad_fade   = mad(rft * rft, -2.0f * rft + 3.0f, asfloat(0x38d1b717u));
                }
                g_rad = mul_zs_s3(rad_fade, g_col);
            }

            float  csm_vis  = (csm_enabled == 0u) ? vis_weight : 1.0f;
            float3 sun_lit  = mul_zs3(sh_blend, sun_phase + ms_col);
            float3 fog_L    = mad(mad(sun_lit, tint_mul, mul_zs_s3(csm_vis, g_rad)), fog_sky_vis, amb_fog);
            float3 base_L   = mad(mul_zs_s3(fog_sky_vis, g_rad), csm_vis, amb_base_vol);

            float  sky_cs   = saturate(mul_zs(asfloat(0x3faaaaabu), cloud_shadow - 0.25f));
            float3 sky_lit  = mul_zs_s3(sky_cs, mul_zs3(sky_scatter, sh_blend));
            sky_lit         = float3(med3_nan(sky_lit.r, 0.0f, sky_clamp), med3_nan(sky_lit.g, 0.0f, sky_clamp), med3_nan(sky_lit.b, 0.0f, sky_clamp));
            sky_lit         = mul_zs_s3(fog_sky_vis, sky_lit);

            float3 step_S       = mad(sky_lit, csm_vis, mad(fog_L, fog_sca, mul_zs3(base_L, base_sca)));
            float3 tot_sca      = (vol_sca_add + base_sca) + fog_sca;
            float  step_sca_max = max(max(tot_sca.r, tot_sca.g), tot_sca.b);

            // Split-depth partial integration + full-step Beer-Lambert integration
            float  t_next   = step_len + t_cur;
            float3 ext_safe = max(asfloat(0x358637bdu), sigma_t);

            if ((t_cur < split_depth) & (split_depth < t_next)) {
                float  k_sp = mul_zs(asfloat(0xbfb8aa3bu), split_depth - t_cur);
                float3 e_sp = float3(exp2(mul_zs(k_sp, sigma_t.r)), exp2(mul_zs(k_sp, sigma_t.g)), exp2(mul_zs(k_sp, sigma_t.b)));
                float3 r_sp = float3(1.0f / ext_safe.r, 1.0f / ext_safe.g, 1.0f / ext_safe.b);
                float3 i_sp = mul_zs3(mul_zs3(1.0f - e_sp, step_S), r_sp);
                split_ins   = mad(i_sp, transm, inscatter);
                split_tr    = mul_zs3(e_sp, transm);
                split_hit   = 1u;
            }

            step_count += 1.0f;
            float  k_dt = mul_zs(asfloat(0xbfb8aa3bu), step_len);
            float3 e_dt = float3(exp2(mul_zs(k_dt, sigma_t.r)), exp2(mul_zs(k_dt, sigma_t.g)), exp2(mul_zs(k_dt, sigma_t.b)));
            float3 r_dt = float3(1.0f / ext_safe.r, 1.0f / ext_safe.g, 1.0f / ext_safe.b);
            float3 i_dt = mul_zs3(mul_zs3(1.0f - e_dt, step_S), r_dt);

            inscatter = mad(i_dt, transm, inscatter);
            transm    = mul_zs3(e_dt, transm);

            float w_step = max(asfloat(0x2b8cbcccu), max(max(i_dt.r, i_dt.g), i_dt.b));
            weight_dist  = mad(w_step, t_cur, weight_dist);
            weight_sum  += w_step;
            float tr_r2  = transm.r * transm.r;
            t_avg        = mad(tr_r2 * tr_r2, t_cur - t_avg, t_avg);

            // 3I: Adaptive step size via 3D LOD & SDF empty-space skip
            float t_norm  = saturate(mul_zs(t_next, inv_ca0_41c));
            float next_dt = step_len;
            if (t_norm < 1.0f) {
                float3 sp      = asfloat(cb_ca0.Load3(cbv_addr(sh_ca0, 0x990u)));
                float4 a9a0    = asfloat(cb_ca0.Load4(cbv_addr(sh_ca0, 0x9a0u)));
                uint4  r_9b0   = cb_ca0.Load4(cbv_addr(sh_ca0, 0x9b0u));
                float3 r_9c8   = asfloat(cb_ca0.Load3(cbv_addr(sh_ca0, 0x9c8u)));
                float  ca0_9c8 = r_9c8.x;
                float  ca0_9d0 = r_9c8.z;
                float3 sdf_f   = float3(float(r_9b0.x), float(r_9b0.y), float(r_9b0.z));
                float3 sdf_m1  = sdf_f - 1.0f;
                float  sdf_ek  = asfloat(r_9b0.w);

                float z_log = mul_zs(a9a0.w, log2(mad(a9a0.z, t_next, 1.0f)));
                Texture3D<float4> tex_step = ResourceDescriptorHeap[slot_t0_460];
                float step_lod = tex_step.SampleLevel(s0, float3(uv, z_log), 0.0f).x;

                int3 sdf_c = int3(
                    (int)min(sdf_m1.x, floor(mul_zs(sdf_f.x, uv.x))),
                    (int)min(sdf_m1.y, floor(mul_zs(sdf_f.y, uv.y))),
                    (int)min(sdf_m1.z, floor(mul_zs(sdf_f.z, z_log))));
                Texture3D<float4> tex_sdf = ResourceDescriptorHeap[slot_t0_6a0];
                float sdf_d = tex_sdf.Load(int4(sdf_c, 0)).x;

                float base_step = mad(saturate(mul_zs(a9a0.y, exp2(mul_zs(a9a0.x, t_next)) - 1.0f)),
                                      mad(mad(t_norm, sp.y - 1.0f, 1.0f), sp.x, asfloat(0xbdcccccdu)),
                                      asfloat(0x3dcccccdu));
                float fade_adj  = saturate(mad(-saturate(1.0f - step_fade), t_norm, step_lod));
                step_fade       = max(0.0f, step_fade - fade_adj);
                float dt_a      = mul_zs(mad(sp.z - 1.0f, fade_adj, 1.0f), base_step);

                float z_sl_start = max(0.0f, mad(exp2(mul_zs(sdf_ek, mul_zs(ca0_9c8, float(sdf_c.z)))) - 1.0f, -ca0_9d0, t_next));
                float tr_max     = max(max(transm.r, transm.g), transm.b);
                float dt_b       = mul_zs(mad(asfloat(0x3dcccccdu), 1.0f - tr_max, 1.0f), sdf_d - z_sl_start);
                next_dt          = min(dt_a, dt_b);
            }
            dt = max(asfloat(0x3dcccccdu), next_dt);

            // Froxel 3D slice stores for representative 3x3 max-depth pixel
            if (is_froxel_writer) {
                int z0 = froxel_slice(t_prev_frox, inv_frox_max, frox_scale68, frox_k);
                int z1 = froxel_slice(t_next,      inv_frox_max, frox_scale68, frox_k);
                if (z0 < z1) {
                    RWTexture3D<float4> rw_ins = ResourceDescriptorHeap[slot_rw_ins];
                    RWTexture3D<float4> rw_tr  = ResourceDescriptorHeap[slot_rw_tr];
                    for (int z = z0; z < z1; ++z) {
                        rw_ins[int3(cell.x, cell.y, z)] = float4(inscatter, 0.0f);
                        rw_tr [int3(cell.x, cell.y, z)] = float4(transm,    1.0f);
                    }
                }
            }

            float next_max_ext = max(max_ext, step_sca_max);
            max_ext = (t_next > hist_depth) ? max_ext : next_max_ext;

            iter += 1;
            float cut = ca0_418.x;
            bool  stop = ((transm.r <= cut) & (transm.g <= cut) & (transm.b <= cut)) |
                         (t_next > t_far) |
                         ((water_hit < 0.0f) | (water_hit > 0.0f)) |
                         (iter > 9999);
            t_prev_frox = t_next;
            t_cur       = t_next;
            if (stop) {
                t_end          = t_next;
                t_froxel_start = t_next;
                break;
            }
        }
    }

    // =========================================================================
    // Phase 4: Froxel tail fill, transmittance remap, motion vectors & UAV stores
    // =========================================================================
    if (is_froxel_writer) {
        int z_s = froxel_slice(t_froxel_start, inv_frox_max, frox_scale68, frox_k);
        if (z_s < 68) {
            int z_far = froxel_slice(t_far, inv_frox_max, frox_scale68, frox_k);
            RWTexture3D<float4> rw_ins = ResourceDescriptorHeap[slot_rw_ins];
            RWTexture3D<float4> rw_tr  = ResourceDescriptorHeap[slot_rw_tr];
            for (int z = z_s; z < 68; ++z) {
                rw_ins[int3(cell.x, cell.y, z)] = float4(inscatter, 0.0f);
                rw_tr [int3(cell.x, cell.y, z)] = float4(transm, (z > z_far) ? 0.0f : 1.0f);
            }
        }
    }

    // Transmittance cutoff remap
    float  cut        = ca0_418.x;
    float  inv_1m_cut = rcp_pos_inf(1.0f - cut);
    float3 tr_out     = saturate(mul_zs_s3(inv_1m_cut, transm   - cut));
    float3 sp_tr_out  = saturate(mul_zs_s3(inv_1m_cut, split_tr - cut));

    float2 ca0_a10 = asfloat(cb_ca0.Load2(cbv_addr(sh_ca0, 0xa10u)));

    // Far water/surface background composite
    if ((water_hit > 0.0f) & (t_end > far_thresh)) {
        float2 bg_uv_scale = asfloat(raw_120.Load2(raw_addr(sh_120, 0x6e0u)));
        float2 bg_uv_bias  = asfloat(raw_120.Load2(raw_addr(sh_120, 0x6ecu)));
        float2 wp_end      = mad(t_end, ray_dir.xy, cam_pos.xy);
        float2 bg_uv       = mad(bg_uv_scale, wp_end, bg_uv_bias);
        t_avg = t_end;
        uint slot_bg = slot_clamp(t_views.Load(((t0 + 608u) >> 5u) << 2u)); // t0+0x260
        Texture2D<float4> tex_bg = ResourceDescriptorHeap[slot_bg];
        float3 bg_col = tex_bg.SampleLevel(s0, bg_uv, 0.0f).rgb;
        float  bg_sc  = max(asfloat(0x3d4ccccdu), saturate(mad(t_end, ca0_a10.x, ca0_a10.y)));
        float3 bg_lit = mul_zs_s3(amb_scale, bg_col);
        inscatter     = mad(mul_zs3(bg_lit, tr_out), bg_sc, inscatter);
        float bg_max  = max(max(bg_lit.r, bg_lit.g), bg_lit.b);
        weight_dist   = mad(bg_max, t_end, weight_dist);
        weight_sum   += bg_max;
        tr_out        = float3(0.0f, 0.0f, 0.0f);
    }

    // Split-buffer selection (before far_depth transmittance scaling)
    bool   use_split = (has_split == 0u) | (split_hit != 0u);
    float3 sec_tr    = use_split ? sp_tr_out : tr_out;
    float3 sec_ins   = use_split ? split_ins : inscatter;
    float  d_fb      = (t_avg > t_start) ? min(t_avg, far_depth) : far_depth;

    if (far_depth < (ca0_914.z + ca0_914.z)) {
        float f_sc = max(asfloat(0x3d4ccccdu), saturate(mad(far_depth, ca0_a10.x, ca0_a10.y)));
        tr_out = mul_zs_s3(f_sc, tr_out);
    }

    // Weighted average depth & motion vector reprojection (prev ViewProj loaded only in Phase 4)
    float  inv_ws = 1.0f / weight_sum;
    float  avg_d  = (weight_sum > 0.0f) ? mul_zs(weight_dist, inv_ws) : weight_dist;
    float  mv_d   = ((weight_sum < 0.0f) | (weight_sum > 0.0f)) ? avg_d : d_fb;
    float3 p_mv   = neg_cam + mad(mv_d, ray_dir, cam_pos);

    float4 vp0 = asfloat(cb_280.Load4(cbv_addr(sh_280, 0x1a0u)));
    float4 vp1 = asfloat(cb_280.Load4(cbv_addr(sh_280, 0x1b0u)));
    float4 vp2 = asfloat(cb_280.Load4(cbv_addr(sh_280, 0x1c0u)));
    float4 vp3 = asfloat(cb_280.Load4(cbv_addr(sh_280, 0x1d0u)));
    float  clip_x = vp3.x + mad(vp2.x, p_mv.z, mad(vp1.x, p_mv.y, mul_zs(vp0.x, p_mv.x)));
    float  clip_y = vp3.y + mad(vp2.y, p_mv.z, mad(vp1.y, p_mv.y, mul_zs(vp0.y, p_mv.x)));
    float  clip_w = vp3.w + mad(vp2.w, p_mv.z, mad(vp1.w, p_mv.y, mul_zs(vp0.w, p_mv.x)));
    float  inv_cw = 1.0f / clip_w;
    float  mv_x   = mad( 0.5f, mul_zs(clip_x, inv_cw), 0.5f - uv.x);
    float  mv_y   = mad(-0.5f, mul_zs(clip_y, inv_cw), 0.5f - uv.y);

    float3 out_ins     = mul_zs_s3(exposure, inscatter);
    float3 out_sec_ins = mul_zs_s3(exposure, sec_ins);
    float  sec_sc      = max(asfloat(0x3d4ccccdu), saturate(mad(split_depth, ca0_a10.x, ca0_a10.y)));
    float3 out_sec_tr  = mul_zs_s3(sec_sc, sec_tr);
    float  avg_w       = mul_zs(weight_sum, 1.0f / max(1.0f, step_count));

    // Vectorized Phase 4 UAV descriptor table loads (3 loads for all 8 2D UAVs)
    uint2 t1_120_140 = t_views.Load2(((t1 + 288u) >> 5u) << 2u); // 0x120, 0x140
    uint3 t1_1a0_1e0 = t_views.Load3(((t1 + 416u) >> 5u) << 2u); // 0x1a0, 0x1c0, 0x1e0
    uint3 t1_200_240 = t_views.Load3(((t1 + 512u) >> 5u) << 2u); // 0x200, 0x220, 0x240

    RWTexture2D<float4> rw_200 = ResourceDescriptorHeap[slot_clamp(t1_200_240.x)];
    RWTexture2D<float4> rw_1c0 = ResourceDescriptorHeap[slot_clamp(t1_1a0_1e0.y)];
    RWTexture2D<float4> rw_140 = ResourceDescriptorHeap[slot_clamp(t1_120_140.y)];
    RWTexture2D<float4> rw_120 = ResourceDescriptorHeap[slot_clamp(t1_120_140.x)];
    RWTexture2D<float4> rw_1e0 = ResourceDescriptorHeap[slot_clamp(t1_1a0_1e0.z)];
    rw_200[pix] = float4(out_ins,     0.0f);
    rw_1c0[pix] = float4(out_sec_ins, 0.0f);
    rw_140[pix] = float4(tr_out,      0.0f);
    rw_120[pix] = float4(out_sec_tr,  0.0f);
    rw_1e0[pix] = float4(mv_x, mv_y, avg_d, avg_w);

    RWTexture2D<float4> rw_240 = ResourceDescriptorHeap[slot_clamp(t1_200_240.z)];
    float4 old_240 = rw_240[pix];
    rw_240[pix] = float4(max(asfloat(0x358637bdu), max_ext), old_240.yzw);

    float luma     = mad(asfloat(0x3d93a92au), out_ins.b, mad(asfloat(0x3e59999au), out_ins.r, mul_zs(asfloat(0x3f372474u), out_ins.g)));
    float tr_max_o = max(max(tr_out.r, tr_out.g), tr_out.b);
    RWTexture2D<float4> rw_1a0 = ResourceDescriptorHeap[slot_clamp(t1_1a0_1e0.x)];
    float4 old_1a0 = rw_1a0[pix];
    rw_1a0[pix] = float4(mad(old_1a0.x, tr_max_o, luma), old_1a0.yzw);

    RWTexture2D<float4> rw_220 = ResourceDescriptorHeap[slot_clamp(t1_200_240.y)];
    rw_220[pix] = float4(0.0f, 0.0f, 0.0f, 0.0f);
}
