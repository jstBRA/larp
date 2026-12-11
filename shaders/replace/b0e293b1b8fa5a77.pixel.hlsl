// Hand-written HLSL replacement for b0e293b1b8fa5a77 (PS_DeferredTextured_a9c57b97,
// 5-MRT deferred G-buffer pixel shader with stochastic detail mapping, COLOR2 luma
// tinting, rain/puddle wetness, Toksvig specular AA, voxel damage clip volumes, and
// dithered alpha discard).
// Eliminates wave64 emulation, 7x software f32->f16->f32 input round-trips, quad
// ballot/discard overhead, and software v_cmp_class_f32 expansions.
//
// Interface (matches the translated console pixel shader):
//   - Root constants b0 space0 (16 dwords: ud2.x=t0, ud2.y=t1, ud2.z=t2, ud3.z=mat_off)
//   - Host descriptor table t252 space1 (slot table) and t253 (raw-view shifts) space1
//   - Static samplers s0 (comparison, space0), s1 (linear clamp, space0)
//   - Inputs: SV_Position (reg 0), COLOR1 (reg 1), TEXCOORD0/9 (reg 2), TEXCOORD1 (reg 3),
//             TEXCOORD4 (reg 4), TEXCOORD3 (reg 5), COLOR2 (reg 6), TEXCOORD10 (reg 7),
//             TEXCOORD17 (reg 8, nointerpolation)
//   - Outputs: SV_Target0..3 (float4), SV_Target4 (float2)

#include "view_heap_layout.hlsli"

cbuffer RootCB : register(b0, space0) {
    uint4 ud0;
    uint4 ud1;
    uint4 ud2;
    uint4 ud3;
};

ByteAddressBuffer      t_views  : register(t252, space1);
ByteAddressBuffer      t_shifts : register(t253, space1);
SamplerComparisonState s0      : register(s0, space0);
SamplerState           s1      : register(s1, space0);

struct PSIn {
    float4 sv_pos       : SV_Position;
    float4 col1         : COLOR1;
    float2 uv           : TEXCOORD0;
    float  dtile        : TEXCOORD9;
    float3 nrm          : TEXCOORD1;
    float4 tan4         : TEXCOORD4;
    float3 wpos         : TEXCOORD3;
    float4 col2         : COLOR2;
    float4 prevp        : TEXCOORD10;
    nointerpolation float4 dither_alpha : TEXCOORD17;
};

struct PSOut {
    float4 rt0 : SV_Target0;
    float4 rt1 : SV_Target1;
    float4 rt2 : SV_Target2;
    float4 rt3 : SV_Target3;
    float2 rt4 : SV_Target4;
};

static const uint DT_MAX_BYTE = 2147483584u;

static ByteAddressBuffer open_raw(uint base, uint off, out uint shift) {
    uint word = t_views.Load(((base + off) >> 5u) << 2u);
    bool in_heap = (word >> 31u) != 0u;
    shift = select(in_heap, word << 4u, t_shifts.Load(min(word, 2097151u) << 2u));
    return ResourceDescriptorHeap[select(in_heap, HEAP_VIEW_SLOT, min(word, NULL_SLOT))];
}

static ByteAddressBuffer open_cbv(uint base, uint off, out uint shift) {
    uint word = t_views.Load(((base + off) >> 5u) << 2u);
    bool in_heap = (word >> 31u) != 0u;
    shift = select(in_heap, word << 4u, 0u);
    return ResourceDescriptorHeap[select(in_heap, HEAP_VIEW_SLOT, min(word, NULL_SLOT))];
}

static Texture2D<float4> open_tex2d(uint base, uint off) {
    return ResourceDescriptorHeap[min(t_views.Load(((base + off) >> 5u) << 2u), NULL_SLOT)];
}

static Texture2DArray<float4> open_tex2d_arr(uint base, uint off) {
    return ResourceDescriptorHeap[min(t_views.Load(((base + off) >> 5u) << 2u), NULL_SLOT)];
}

static uint raw_addr(uint shift, uint off) {
    uint sum = shift + off;
    uint res = select(sum < shift, off, sum);
    return min(res, DT_MAX_BYTE);
}

static float mul_zs(float a, float b) {
    return select((a == 0.0f) | (b == 0.0f), 0.0f, a * b);
}

static float rcp_pos_inf(float x) {
    float r = rcp(x);
    return select(isinf(r), abs(r), r);
}

static float srgb_to_lin(float c) {
    if (c > asfloat(0x3d25aee6u)) {
        return exp2(asfloat(0x4019999au) * log2(asfloat(0x3f72a76fu) * (c + asfloat(0x3d6147aeu))));
    }
    return asfloat(0x3d9e8391u) * c;
}

static float rdn_sin_turns(float t) {
    float r = t - round(t);
    r = select(t == 0.0f, t, r);
    return select(abs(r) == 0.5f, 0.0f, sin(r * asfloat(0x40c90fdbu)));
}

static float rdn_fract(float x) {
    return min(frac(x), asfloat(0x3f7fffffu));
}

PSOut main(PSIn pin) {
    const uint t0 = ud2.x;
    const uint t1 = ud2.y;
    const uint t2 = ud2.z;

    uint sh_ac0, sh_t1_060, sh_t1_0e0, sh_t1_1a0, sh_640, sh_6e0, sh_120, sh_t2_000;
    ByteAddressBuffer b_ac0    = open_raw(t0, 0x0ac0u, sh_ac0);
    ByteAddressBuffer b_t1_060 = open_raw(t1, 0x0060u, sh_t1_060);
    ByteAddressBuffer b_t1_0e0 = open_raw(t1, 0x00e0u, sh_t1_0e0);
    ByteAddressBuffer b_t1_1a0 = open_cbv(t1, 0x01a0u, sh_t1_1a0);
    ByteAddressBuffer b_640    = open_raw(t0, 0x0640u, sh_640);
    ByteAddressBuffer b_6e0    = open_raw(t0, 0x06e0u, sh_6e0);
    ByteAddressBuffer b_120    = open_raw(t0, 0x0120u, sh_120);
    ByteAddressBuffer b_t2_000 = open_cbv(t2, 0x0000u, sh_t2_000);

    // Load bindless texture slots from material table (offsets 0, 4, 12, 16, 20)
    uint  mat_base = ud3.z & ~3u;
    uint4 sl0 = b_ac0.Load4(raw_addr(sh_ac0, mat_base)) & 0x07ffffffu;
    uint2 sl1 = b_ac0.Load2(raw_addr(sh_ac0, mat_base + 16u)) & 0x07ffffffu;
    uint  slot_alb = sl0.x;
    uint  slot_msk = sl0.y;
    uint  slot_det = sl0.w;
    uint  slot_orm = sl1.x;
    uint  slot_nrm = sl1.y;

    // Camera-space position reconstruction from SV_Position
    float4 c_screen = asfloat(b_t1_0e0.Load4(raw_addr(sh_t1_0e0, 0x44u)));
    float3 r0       = asfloat(b_t1_0e0.Load3(raw_addr(sh_t1_0e0, 0x10u)));
    float3 r1       = asfloat(b_t1_0e0.Load3(raw_addr(sh_t1_0e0, 0x1cu)));
    float3 r2       = asfloat(b_t1_0e0.Load3(raw_addr(sh_t1_0e0, 0x28u)));
    float3 cam_off  = asfloat(b_t1_1a0.Load3(raw_addr(sh_t1_1a0, 0xc0u)));

    float ndc_x = mad(pin.sv_pos.x + pin.sv_pos.x, c_screen.z, -1.0f);
    float ndc_y = mad(-(pin.sv_pos.y + pin.sv_pos.y), c_screen.w, 1.0f);
    float3 ray = float3(
        mad(r0.x, ndc_x, mad(ndc_y, r0.y, r0.z)),
        mad(r1.x, ndc_x, mad(ndc_y, r1.y, r1.z)),
        mad(r2.x, ndc_x, mad(ndc_y, r2.y, r2.z)));
    float3 pos_cam = float3(mul_zs(ray.x, pin.sv_pos.w), mul_zs(ray.y, pin.sv_pos.w), mul_zs(ray.z, pin.sv_pos.w));

    // Rain / wetness occlusion map lookup
    uint2  c640_214 = b_640.Load2(raw_addr(sh_640, 0x214u));
    float3 rel_w    = pin.wpos - cam_off;
    float  rain_vis;
    if ((c640_214.x & 1u) == 0u) {
        float3 rs = asfloat(b_640.Load3(raw_addr(sh_640, 0x94u)));
        float3 rb = asfloat(b_640.Load3(raw_addr(sh_640, 0xa0u)));
        float  ru = mad(rs.x, rel_w.x, rb.x);
        float  rv = mad(rs.y, rel_w.y, rb.y);
        float  rz = saturate(mad(rs.z, rel_w.z, rb.z));
        rain_vis  = open_tex2d(t0, 0x1460u).SampleCmpLevelZero(s0, float2(ru, rv), rz);
    } else {
        float3 rs   = asfloat(b_640.Load3(raw_addr(sh_640, 0xacu)));
        float3 rb   = asfloat(b_640.Load3(raw_addr(sh_640, 0xb8u)));
        uint2  c1d4 = b_640.Load2(raw_addr(sh_640, 0x1d4u));
        uint   c1f8 = b_640.Load(raw_addr(sh_640, 0x1f8u));
        float  ru   = mad(rs.x, rel_w.x, rb.x);
        float  rv   = mad(rs.y, rel_w.y, rb.y);
        float  rz   = saturate(mad(rs.z, rel_w.z, rb.z));
        float  rd   = open_tex2d(t0, 0x1440u).Sample(s1, float2(ru, rv)).x;

        float h_lo  = f16tof32(c1d4.y);
        float h_hi  = f16tof32(c1d4.y >> 16u);
        float s_lo  = f16tof32(c1d4.x);
        float s_hi  = f16tof32(c1d4.x >> 16u);
        float t_lo  = f16tof32(c1f8);
        float inv_h = rcp_pos_inf(h_lo - h_hi);
        float inv_s = rcp_pos_inf(s_lo - t_lo);
        float t_d   = saturate(mul_zs(inv_h, (rz - rd) - h_hi));
        float e_d   = exp2(mul_zs(asfloat(0xbfb8aa3bu), t_d) * s_hi);
        rain_vis    = saturate(mul_zs(inv_s, e_d - t_lo));
    }

    // Load material CBV blocks
    float2 cb_98  = asfloat(b_t2_000.Load2(raw_addr(sh_t2_000, 0x98u)));
    float  cb_60  = asfloat(b_t2_000.Load(raw_addr(sh_t2_000, 0x60u)));
    float  cb_74  = asfloat(b_t2_000.Load(raw_addr(sh_t2_000, 0x74u)));
    float4 cb_d4  = asfloat(b_t2_000.Load4(raw_addr(sh_t2_000, 0xd4u)));
    float4 cb_50  = asfloat(b_t2_000.Load4(raw_addr(sh_t2_000, 0x50u)));
    float4 cb_e0  = asfloat(b_t2_000.Load4(raw_addr(sh_t2_000, 0xe0u)));
    float4 cb_f0  = asfloat(b_t2_000.Load4(raw_addr(sh_t2_000, 0xf0u)));
    float3 cb_a0  = asfloat(b_t2_000.Load3(raw_addr(sh_t2_000, 0xa0u)));
    float  cb_108 = asfloat(b_t2_000.Load(raw_addr(sh_t2_000, 0x108u)));
    float2 cb_20  = asfloat(b_t2_000.Load2(raw_addr(sh_t2_000, 0x20u)));
    float  cb_4c  = asfloat(b_t2_000.Load(raw_addr(sh_t2_000, 0x4cu)));

    // Orthonormal tangent basis (N, T, B = cross(T, N) * tan4.w)
    float3 N_raw = pin.nrm;
    float3 T_raw = pin.tan4.xyz;
    float3 B_raw = cross(T_raw, N_raw) * pin.tan4.w;
    float3 N_n   = N_raw * rsqrt(dot(N_raw, N_raw));
    float3 T_n   = T_raw * rsqrt(dot(T_raw, T_raw));
    float3 B_n   = B_raw * rsqrt(dot(B_raw, B_raw));

    // Sample primary material maps
    SamplerState samp67 = SamplerDescriptorHeap[67];
    SamplerState samp75 = SamplerDescriptorHeap[75];
    SamplerState samp82 = SamplerDescriptorHeap[82];

    Texture2D<float4> tex_msk = ResourceDescriptorHeap[min(slot_msk, TITLE_LIMIT)];
    Texture2D<float4> tex_orm = ResourceDescriptorHeap[min(slot_orm, TITLE_LIMIT)];
    Texture2D<float4> tex_alb = ResourceDescriptorHeap[min(slot_alb, TITLE_LIMIT)];
    Texture2D<float4> tex_nrm = ResourceDescriptorHeap[min(slot_nrm, TITLE_LIMIT)];

    float3 msk_s = tex_msk.Sample(samp67, pin.uv).xyz;
    float2 orm_s = tex_orm.Sample(samp67, pin.uv).xy;
    float3 alb_s = tex_alb.Sample(samp82, pin.uv).xyz;
    float2 nrm_s = tex_nrm.Sample(samp75, pin.uv).xy;

    // Uniform material class parameter
    float v8_sat = saturate(cb_60 + saturate(-cb_98.x));

    // Optional UV rotation for detail maps
    float2 duv_base = pin.uv;
    if (asuint(cb_e0.w) != 0u) {
        float ang = mul_zs(asfloat(0x3b360b60u), cb_e0.w);
        float t_r = mad(asfloat(0x3b360b60u), cb_e0.w, -trunc(ang));
        float sn  = rdn_sin_turns(t_r);
        float cs  = cos(t_r * asfloat(0x40c90fdbu));
        duv_base = float2(
            mad(cs, pin.uv.x, -mul_zs(sn, pin.uv.y)),
            mad(cs, pin.uv.y,  mul_zs(sn, pin.uv.x)));
    }

    // Detail map lookup (single or stochastic 2-tap texture bombing)
    float d_nx = 0.0f;
    float d_ny = 0.0f;
    float d_h  = 0.5f;
    if (cb_d4.y != 24.0f || cb_d4.z != 24.0f) {
        float d_str   = select(cb_e0.x < 0.0f, msk_s.x, cb_e0.x);
        float d_slice = cb_e0.y;
        if (cb_e0.y < 0.0f) {
            uint3 lut_w = b_t2_000.Load3(raw_addr(sh_t2_000, 0x110u));
            uint  sh_b  = ((uint)mul_zs(16.0f, msk_s.y)) << 1u;
            uint  idx_u = ((lut_w.x >> sh_b) & 3u) | (((lut_w.y >> sh_b) & 3u) << 2u) | (((lut_w.z >> sh_b) & 3u) << 4u);
            d_slice = (float)(idx_u & 0xffu);
        }
        float slice_idx = round(trunc(d_slice));
        float2 duv = float2(
            mul_zs(mul_zs(cb_d4.y, pin.dtile), duv_base.x),
            mul_zs(mul_zs(cb_d4.z, pin.dtile), duv_base.y));

        Texture2DArray<float4> tex_det = ResourceDescriptorHeap[min(slot_det, TITLE_LIMIT)];
        float3 det_rgb;
        if (cb_e0.z != 0.0f) {
            SamplerState samp66 = SamplerDescriptorHeap[66];
            float  noise = open_tex2d_arr(t0, 0x13c0u).SampleLevel(samp66, float3(mul_zs(0.02f, duv.x), mul_zs(0.02f, duv.y), 0.0f), 0.0f).x;
            float2 dux   = ddx_coarse(duv);
            float2 duy   = ddy_coarse(duv);
            float  ns8   = mul_zs(8.0f, noise);
            float  kf    = rdn_fract(ns8);
            float  k0    = floor(ns8);
            float  k1    = k0 + 1.0f;
            float  t0_s  = mad(asfloat(0x3ef47644u), k0, -trunc(mul_zs(asfloat(0x3ef47644u), k0)));
            float  t1_s  = mad(asfloat(0x3ef47644u), k1, -trunc(mul_zs(asfloat(0x3ef47644u), k1)));
            float  o0    = rdn_sin_turns(t0_s);
            float  o1    = rdn_sin_turns(t1_s);
            float3 s_a   = tex_det.SampleGrad(samp75, float3(duv.x + o0, duv.y + o0, slice_idx), dux, duy).xyz;
            float3 s_b   = tex_det.SampleGrad(samp75, float3(duv.x + o1, duv.y + o1, slice_idx), dux, duy).xyz;
            float  hb    = saturate(mad(asfloat(0xbdcccccd), ((s_a.x + s_a.z) + s_a.y) - s_b.z - s_b.x - s_b.y, kf));
            det_rgb = mad(hb, s_b - s_a, s_a);
        } else {
            det_rgb = tex_det.Sample(samp75, float3(duv, slice_idx)).xyz;
        }
        float2 dn_raw = mad(det_rgb.xy, 2.0f, -1.0f);
        float  dn_k   = mul_zs(cb_d4.x, d_str);
        d_h  = mad(det_rgb.z - 0.5f, d_str, 0.5f);
        d_nx = mul_zs(dn_k, dn_raw.x);
        d_ny = mul_zs(dn_k, dn_raw.y);
    }

    // Detail height overlay on roughness, mask, and albedo multiplier
    float rough_base = saturate(mad(0.5f * saturate(mad(d_h, 2.0f, -1.0f)), cb_f0.z,
                                    mad(cb_f0.y, saturate(mad(d_h, -2.0f, 1.0f)), orm_s.y)));
    float alb_det_k  = mad(mad(saturate(d_h), 2.0f, -1.0f), cb_f0.x, 1.0f);
    float msk_z2     = msk_s.z + msk_s.z;
    float ov_low     = mad(msk_z2, d_h, -msk_s.z);
    float ov_hi      = mad(-(2.0f * (1.0f - msk_s.z)), 1.0f - d_h, mad(-msk_z2, d_h, 1.0f));
    float ov_comb    = mad(ov_hi, select(msk_s.z >= 0.5f, 1.0f, 0.0f), ov_low);
    float h_bump     = mul_zs(cb_108, ov_comb);

    // Combine base + detail tangent-space normal and transform to world space
    float2 bn    = mad(nrm_s, 2.0f, -1.0f);
    float  k_rnm = 0.5f * mad(bn.x, -d_nx, 2.0f - mul_zs(bn.y, d_ny));
    float2 cn    = mad(k_rnm, bn, float2(d_nx, d_ny));
    float  cz    = sqrt(max(asfloat(0x38d1b717u), mad(-cn.x, cn.x, mad(-cn.y, cn.y, 1.0f))));
    if (cb_74 != 1.0f) {
        cn = float2(mul_zs(cb_74, cn.x), mul_zs(cb_74, cn.y));
    }
    float3 wn = mad(cn.x, T_n, mad(cn.y, B_n, cz * N_n));
    float  inv_wn = rsqrt(dot(wn, wn));
    wn = float3(mul_zs(wn.x, inv_wn), mul_zs(wn.y, inv_wn), mul_zs(wn.z, inv_wn));

    // Tint color sRGB -> linear, vertex COLOR1 tint + COLOR2 luminance overlay
    float3 tint_lin = float3(srgb_to_lin(cb_a0.x), srgb_to_lin(cb_a0.y), srgb_to_lin(cb_a0.z));
    float3 alb_det  = alb_s * alb_det_k;
    float3 alb_col  = alb_det * mad(cb_98.y, tint_lin - pin.col1.xyz, pin.col1.xyz);
    float  luma_k   = mul_zs(cb_20.y, mad(asfloat(0x3d93a92au), alb_col.z,
                             mad(asfloat(0x3e59999au), alb_col.x, asfloat(0x3f372474u) * alb_col.y)));
    float  c2_w     = mul_zs(cb_20.x, pin.col2.w);
    alb_col = mad(mad(luma_k, pin.col2.xyz, -alb_col), c2_w, alb_col);

    // Rain puddle map, wetness, and grazing roughness
    SamplerState samp66_p = SamplerDescriptorHeap[66];
    float2 rain_uv  = mad(asfloat(c640_214.y), pos_cam.xy - cam_off.xy, 0.5f);
    float  puddle_s = open_tex2d(t0, 0x0c40u).SampleLevel(samp66_p, rain_uv, 0.0f).x;

    float4 c6e0_138 = asfloat(b_6e0.Load4(raw_addr(sh_6e0, 0x138u)));
    float  c640_e8  = asfloat(b_640.Load(raw_addr(sh_640, 0xe8u)));
    uint   c640_1f8 = b_640.Load(raw_addr(sh_640, 0x1f8u));
    uint   c640_224 = b_640.Load(raw_addr(sh_640, 0x224u));
    float  inst_00  = asfloat(b_t1_060.Load(min(sh_t1_060, DT_MAX_BYTE)));
    uint   obj_id   = b_t1_060.Load(raw_addr(sh_t1_060, 0x14u));

    float  p_clamp = clamp(puddle_s, f16tof32(c640_224), f16tof32(c640_224 >> 16u));
    float  wet_s   = saturate(mul_zs(asfloat(0x3fc4ec4fu), N_raw.z - c640_e8));
    float  wet_sc  = asfloat(0x3f010101u) - f16tof32(c640_1f8 >> 16u);
    float  wet_f   = select(inst_00 <= 0.0f, mul_zs(mul_zs(mul_zs(p_clamp, rain_vis), wet_s), wet_sc), 0.0f);
    float  wet_out = clamp(mad(-saturate(mad(10.0f, -wet_f, 1.0f)), cb_50.y, wet_f), -1.0f, 1.0f);

    float  inv_pc = rsqrt(dot(pos_cam, pos_cam));
    float3 view_n = float3(mul_zs(pos_cam.x, -inv_pc), mul_zs(pos_cam.y, -inv_pc), mul_zs(pos_cam.z, -inv_pc));
    float  ndv    = dot(wn, view_n);
    float  fg     = saturate(1.0f - ndv);
    float  fg2    = fg * fg;
    float  fg4    = fg2 * fg2;
    float  fg10   = mul_zs(fg4 * fg4, fg2);
    float  graz_d = mul_zs(fg10, mad(cb_50.z + 1.0f, rough_base, -rough_base));

    // Distance-based AO / micro-detail modulation
    float  d_t  = saturate(mul_zs(rcp_pos_inf(c6e0_138.y - c6e0_138.x), pin.sv_pos.w - c6e0_138.x));
    float  s_k  = 1.0f - sqrt(abs(c6e0_138.z));
    if (c6e0_138.z > 0.0f) s_k = rcp(s_k);
    float  dt_k = mul_zs(c6e0_138.w - d_t, s_k);
    float  d_curve = (c6e0_138.w > d_t)
        ? mul_zs(mul_zs(c6e0_138.w, d_t), rcp(dt_k + d_t))
        : mad(mul_zs(1.0f - c6e0_138.w, d_t - 1.0f), rcp((asfloat(0x3f800008u) - d_t) - dt_k), 1.0f);
    d_curve = saturate(d_curve);

    float c6e0_134 = asfloat(b_6e0.Load(raw_addr(sh_6e0, 0x134u)));
    float c6e0_130 = asfloat(b_6e0.Load(raw_addr(sh_6e0, 0x130u)));
    float det_att  = mad(c6e0_134 - c6e0_130, d_curve, c6e0_130);
    float micro_v  = mul_zs(det_att, cb_50.x + mul_zs(cb_4c, (msk_s.z + asfloat(0xbefcfcfdu)) + h_bump));

    // IGN dither
    uint  frame_raw = b_6e0.Load(raw_addr(sh_6e0, 0x5f0u));
    uint  frame_i   = (frame_raw + 19u) & 63u;
    float fk  = asfloat(0x40b2d2d8u) * (float)frame_i;
    float ign = rdn_fract(asfloat(0x4253ee82u) * rdn_fract(mad(asfloat(0x3d897143u), pin.sv_pos.x + fk, asfloat(0x3bbf4590u) * (pin.sv_pos.y + fk))));

    // Toksvig specular AA
    float rough_out = rough_base + graz_d;
    float tok_w = asfloat(b_t2_000.Load(raw_addr(sh_t2_000, 0x84u)));
    if (tok_w > 0.0f) {
        float3 dnx   = ddx_coarse(wn);
        float3 dny   = ddy_coarse(wn);
        float  tok_s = asfloat(b_6e0.Load(raw_addr(sh_6e0, 0x620u)));
        float  var_n = mul_zs(mul_zs(mul_zs(tok_w, 0.15915494f), dot(dnx, dnx) + dot(dny, dny)), tok_s + 1.0f);
        rough_out = saturate(rough_out + sqrt(min(asfloat(0x3e3851ecu), var_n)));
    }

    // 12-bit oct normal packing into 3x UNORM8
    float inv_l1 = rcp(abs(wn.x) + abs(wn.y) + abs(wn.z));
    float ex = mul_zs(wn.x, inv_l1);
    float ey = mul_zs(wn.y, inv_l1);
    float ez = saturate(mul_zs(wn.z, -inv_l1));
    uint  qx = (uint)mad(asfloat(0x44fff000u), mad(wn.x, inv_l1, select(ex >= 0.0f, ez, -ez)), asfloat(0x44fff000u));
    uint  qy = (uint)mad(asfloat(0x44fff000u), mad(wn.y, inv_l1, select(ey >= 0.0f, ez, -ez)), asfloat(0x44fff000u));
    uint  opk = (qy << 12u) | qx;
    float3 oct_rgb = asfloat(0x3b808081u) * float3((float)(opk & 0xffu), (float)((opk >> 8u) & 0xffu), (float)((opk >> 16u) & 0xffu));

    // Material class (uniform s79 > 0 -> class 5)
    bool  has_v8 = (v8_sat > 0.0f);
    float rt0_w  = select(has_v8, asfloat(0x3ca0a0a1u), 0.0f);
    float rt2_w  = select(has_v8, v8_sat, 0.5f);

    // Metallic / dielectric albedo & F0 encoding
    float2 c6e0_6c0 = asfloat(b_6e0.Load2(raw_addr(sh_6e0, 0x6c0u)));
    float  max_alb  = max(max(alb_col.x, alb_col.y), alb_col.z);
    float  met_k    = saturate(mul_zs(rcp_pos_inf(c6e0_6c0.y - c6e0_6c0.x), max_alb - c6e0_6c0.x));
    float  f0_scale = saturate(mad(cb_50.w, asfloat(0x3d23d70au), asfloat(0x3d23d70au)));

    float  one_m_met = saturate(1.0f - orm_s.x);
    float3 diff_out  = alb_col * one_m_met;
    float3 f0_lin    = mad(-orm_s.x, mad(-met_k, f0_scale, alb_col), mad(-met_k, f0_scale, 1.0f));
    float3 f0_enc    = sqrt(1.0f - sqrt(f0_lin));

    // Curvature / height + object ID + dither
    float n_dot_v_raw = max(asfloat(0x3e31ceafu), dot(N_raw, view_n));
    float cur_v = mul_zs(micro_v, rcp(mul_zs(mul_zs(asfloat(0x40384a12u), n_dot_v_raw), c6e0_134)));
    float cur_s = asfloat((asuint(cur_v) & 0x80000000u) | (asuint(sqrt(abs(cur_v))) & 0x7fffffffu));
    float cur_p = saturate(mad(cur_s, 0.5f, 0.5f));
    float d_jit = mad(ign, asfloat(0x3c008081u), asfloat(0xbb808081u));

    // Motion vector
    float  inv_pw = rcp(pin.prevp.w);
    float2 mv = float2(
        (mul_zs(pin.prevp.x, inv_pw) - pin.sv_pos.x) + 0.5f * c_screen.x,
        (mul_zs(pin.prevp.y, inv_pw) - pin.sv_pos.y) + 0.5f * c_screen.y);

    // Optional voxel destruction / clip volume filtering
    float clip_vis = 1.0f;
    if ((b_120.Load(raw_addr(sh_120, 0x28u)) & 1u) != 0u) {
        uint sh_b20, sh_320;
        ByteAddressBuffer b_b20 = open_raw(t0, 0x0b20u, sh_b20);
        ByteAddressBuffer b_320 = open_raw(t0, 0x0320u, sh_320);
        uint ent_idx   = b_b20.Load(raw_addr(sh_b20, obj_id * 48u + 36u)) & 0xffffu;
        uint ent_off   = ent_idx * 76u;
        uint ent_flags = b_320.Load(raw_addr(sh_320, ent_off + 72u));
        if ((ent_flags & 16u) == 0u) {
            uint sh_8e0;
            ByteAddressBuffer b_8e0 = open_raw(t0, 0x08e0u, sh_8e0);
            uint  vol_cnt = b_320.Load(raw_addr(sh_320, ent_off));
            float max_d   = max(asfloat(b_120.Load(raw_addr(sh_120, 0x20u))), 0.0f);

            bool   found      = false;
            float  hit_dist   = 0.0f;
            float3 hit_grid_p = 0.0f;
            uint3  hit_dims   = 0u;
            uint   hit_vbase  = 0u;

            for (uint vi = 0u; vi < vol_cnt; ++vi) {
                uint   vol_id  = b_320.Load(raw_addr(sh_320, ent_off + 4u + (vi << 2u)));
                uint   vol_off = vol_id * 84u;
                uint   vbase   = b_8e0.Load(raw_addr(sh_8e0, vol_off));
                float4 m0      = asfloat(b_8e0.Load4(raw_addr(sh_8e0, vol_off + 4u)));
                float4 m1      = asfloat(b_8e0.Load4(raw_addr(sh_8e0, vol_off + 20u)));
                float4 m2      = asfloat(b_8e0.Load4(raw_addr(sh_8e0, vol_off + 36u)));
                uint4  pk_min  = b_8e0.Load4(raw_addr(sh_8e0, vol_off + 52u));
                float3 bmax    = asfloat(b_8e0.Load3(raw_addr(sh_8e0, vol_off + 68u)));

                uint3  dims_u  = uint3(pk_min.x & 0x3ffu, (pk_min.x >> 10u) & 0x3ffu, (pk_min.x >> 20u) & 0x3ffu);
                float3 dims_f  = float3(dims_u);
                float3 bmin    = asfloat(pk_min.yzw);
                float3 cell_sz = (bmax - bmin) * rcp(dims_f);

                float3 dp = rel_w - float3(m0.w, m1.w, m2.w);
                float3 lp = float3(
                    mad(m2.x, dp.z, mad(m1.x, dp.y, mul_zs(m0.x, dp.x))),
                    mad(m2.y, dp.z, mad(m1.y, dp.y, mul_zs(m0.y, dp.x))),
                    mad(m2.z, dp.z, mad(m1.z, dp.y, mul_zs(m0.z, dp.x))));
                float3 gp = (lp - bmin) * rcp(cell_sz);

                bool inside = (gp.x >= 0.0f) & (gp.y >= 0.0f) & (gp.z >= 0.0f)
                            & (gp.x < dims_f.x) & (gp.y < dims_f.y) & (gp.z < dims_f.z);
                float dist;
                if (inside) {
                    float3 e = min(dims_f - gp, gp) * cell_sz;
                    dist = -min(min(e.x, e.y), e.z);
                } else {
                    float3 df = (gp - clamp(gp, 0.0f, dims_f)) * cell_sz;
                    dist = sqrt(dot(df, df));
                }

                if (vbase != 0xffffffffu && dist <= max_d) {
                    found      = true;
                    hit_dist   = dist;
                    hit_grid_p = gp;
                    hit_dims   = dims_u;
                    hit_vbase  = vbase;
                    break;
                }
            }

            if (found && hit_dist <= 0.0f) {
                int3   base_i    = int3(floor(hit_grid_p));
                float  falloff_p = asfloat(b_120.Load(raw_addr(sh_120, 0x0cu)));
                float3 c_off     = 0.5f - hit_grid_p;
                float  w_sum     = 0.0f;
                float  occ_sum   = 0.0f;

                for (int ix = -1; ix <= 1; ++ix) {
                    int   px = base_i.x + ix;
                    float dx = (float)px + c_off.x;
                    float dx2 = dx * dx;
                    bool  ok_x = ((uint)px < hit_dims.x);
                    for (int iy = -1; iy <= 1; ++iy) {
                        int   py = base_i.y + iy;
                        float dy = (float)py + c_off.y;
                        float dxy2 = mad(dy, dy, dx2);
                        bool  ok_xy = ok_x & ((uint)py < hit_dims.y);
                        for (int iz = -1; iz <= 1; ++iz) {
                            int   pz = base_i.z + iz;
                            float dz = (float)pz + c_off.z;
                            float r  = sqrt(mad(dz, dz, dxy2));
                            float w  = exp2(mul_zs(falloff_p, log2(saturate(mul_zs(asfloat(0xbf2aaaabu), r + asfloat(0xbfc00000u))))));
                            if (ok_xy & ((uint)pz < hit_dims.z)) {
                                uint lin = ((uint)pz * hit_dims.y + (uint)py) * hit_dims.x + (uint)px;
                                uint wd  = b_ac0.Load(raw_addr(sh_ac0, ((lin >> 3u) & 0x1ffffffcu) + hit_vbase));
                                if ((wd & (1u << (lin & 31u))) != 0u) {
                                    occ_sum += w;
                                }
                            }
                            w_sum += w;
                        }
                    }
                }
                clip_vis = mad(-occ_sum, rcp(w_sum), 1.0f);
            }
        }
    }

    // Dithered alpha discard
    uint sh_t1_020;
    ByteAddressBuffer b_t1_020 = open_raw(t1, 0x0020u, sh_t1_020);
    uint  inv_dither = b_t1_020.Load(raw_addr(sh_t1_020, 0x20u));
    float d_alpha    = pin.dither_alpha.x;
    float thresh     = select(inv_dither != 0u, mad(-clip_vis, d_alpha, 1.0f), mul_zs(clip_vis, d_alpha));
    uint  f2   = (frame_raw + 9u) & 63u;
    float fk2  = asfloat(0x40b2d2d8u) * (float)f2;
    float ign2 = rdn_fract(asfloat(0x4253ee82u) * rdn_fract(mad(asfloat(0x3d897143u), pin.sv_pos.x + fk2, asfloat(0x3bbf4590u) * (pin.sv_pos.y + fk2))));
    if (ign2 > thresh) {
        discard;
    }

    PSOut o;
    o.rt0 = float4(diff_out, rt0_w);
    o.rt1 = float4(1.0f - rough_out, oct_rgb);
    o.rt2 = float4(f0_enc, rt2_w);
    o.rt3 = float4(
        saturate(cur_p + d_jit),
        saturate(d_jit + wet_out),
        asfloat(0x3b808081u) * (float)(obj_id & 0xffu),
        asfloat(0x3b808081u) * (float)((obj_id >> 8u) & 0xffu));
    o.rt4 = mv;
    return o;
}
