// Hand-written HLSL replacement for d9fcb8a4425fc59b (PS_DeferredTexturedStdNC_48fb7423,
// standard deferred G-buffer pixel shader — eliminates wave64 live-quad emulation,
// redundant software f32->f16->f32 round-trips on vertex inputs, and scalar wave ballots).
//
// Interface (matches the translated console pixel shader):
//   - Root constants b0 space0 (16 dwords: ud2.x=t0, ud2.y=t1, ud2.z=t2, ud3.z=mat_off)
//   - Host descriptor table t252 space1 (slot table) and t253 (raw-view shifts) space1
//   - Inputs: SV_ClipDistance0 (reg 0), SV_Position (reg 1), TEXCOORD0..7 (regs 2..6), SV_IsFrontFace (reg 7)
//   - Outputs: SV_Target0 (float4), SV_Target1 (float4, xyz), SV_Target2 (float2)

#include "view_heap_layout.hlsli"

cbuffer RootCB : register(b0, space0) {
    uint4 ud0;
    uint4 ud1;
    uint4 ud2;
    uint4 ud3;
};

ByteAddressBuffer t_views  : register(t252, space1);
ByteAddressBuffer t_shifts : register(t253, space1);

struct PSIn {
    float  clip_dist         : SV_ClipDistance0;
    float4 sv_pos            : SV_Position;
    nointerpolation uint4 t0 : TEXCOORD0;
    float4 t1                : TEXCOORD1;
    float4 t2                : TEXCOORD2;
    float2 t4                : TEXCOORD4;
    float2 t5                : TEXCOORD5;
    float3 t6                : TEXCOORD6;
    float  t7                : TEXCOORD7;
    bool   is_front          : SV_IsFrontFace;
};

struct PSOut {
    float4 rt0 : SV_Target0;
    float4 rt1 : SV_Target1;
    float2 rt2 : SV_Target2;
};

static const uint GB_MAX_BYTE = 2147483584u;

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

static uint raw_addr(uint shift, uint off) {
    uint sum = shift + off;
    uint res = select(sum < shift, off, sum);
    return min(res, GB_MAX_BYTE);
}

static float mul_zs(float a, float b) {
    return select((a == 0.0f) | (b == 0.0f), 0.0f, a * b);
}

PSOut main(PSIn pin) {
    const uint t0 = ud2.x;
    const uint t1 = ud2.y;
    const uint t2 = ud2.z;

    uint sh_6e0;
    ByteAddressBuffer b_6e0 = open_raw(t0, 0x06e0u, sh_6e0);
    uint  frame_i = (b_6e0.Load(raw_addr(sh_6e0, 0x5f0u)) + 9u) & 63u;
    float fk  = asfloat(0x40b2d2d8u) * (float)frame_i;
    float ign = frac(asfloat(0x4253ee82u) * frac(mad(asfloat(0x3d897143u), pin.sv_pos.x + fk, asfloat(0x3bbf4590u) * (pin.sv_pos.y + fk))));

    // Dither discard #1 (LOD crossfade / alpha fade in TEXCOORD0.y high f16)
    float dither_a = f16tof32(pin.t0.y >> 16u);
    if (ign > dither_a * dither_a) {
        discard;
    }

    uint sh_ac0, sh_t1_080, sh_t2_000;
    ByteAddressBuffer b_ac0    = open_raw(t0, 0x0ac0u, sh_ac0);
    ByteAddressBuffer b_t1_080 = open_raw(t1, 0x0080u, sh_t1_080);
    ByteAddressBuffer b_t2_000 = open_cbv(t2, 0x0000u, sh_t2_000);

    uint3  tex_slots = b_ac0.Load3(raw_addr(sh_ac0, ud3.z & ~3u)) & 0x07ffffffu;
    float2 scr_half  = 0.5f * asfloat(b_t1_080.Load2(raw_addr(sh_t1_080, 0x44u)));
    float  norm_str  = asfloat(b_t2_000.Load(raw_addr(sh_t2_000, 0x2cu)));
    uint   fade_en   = b_t2_000.Load(raw_addr(sh_t2_000, 0xc8u));

    Texture2D<float4> tex_alb = ResourceDescriptorHeap[min(tex_slots.x, TITLE_LIMIT)];
    SamplerState      samp82  = SamplerDescriptorHeap[82];
    float2 uv = pin.t5;

    float lod_val = tex_alb.CalculateLevelOfDetail(samp82, uv);
    bool  lod_le0 = (0.0f >= lod_val);

    // Distance fade dither discard #2
    float fade = 1.0f;
    if (fade_en != 0u) {
        float2 f5e8 = asfloat(b_6e0.Load2(raw_addr(sh_6e0, 0x5e8u)));
        fade = saturate(mul_zs(f5e8.y, pin.sv_pos.w - f5e8.x));
    }
    if (ign > min(1.0f, fade)) {
        discard;
    }

    // Secondary oct-encoded normal from TEXCOORD0.z
    float ox = mad(f16tof32(pin.t0.z), 2.0f, -1.0f);
    float oy = mad(f16tof32(pin.t0.z >> 16u), 2.0f, -1.0f);
    float oz = (1.0f - abs(ox)) - abs(oy);
    float ot = saturate(-oz);
    float onx = ox + ((ox >= 0.0f) ? -ot : ot);
    float ony = oy + ((oy >= 0.0f) ? -ot : ot);
    float inv_on = rsqrt(mad(oz, oz, mad(onx, onx, ony * ony)));
    float3 n_wet = float3(mul_zs(onx, inv_on), mul_zs(ony, inv_on), mul_zs(oz, inv_on));

    // Tangent frame (t1.xyz = N, t2.xyz = T, bitangent sign = t0.w hi f16)
    float3 N = pin.t1.xyz;
    float3 T = pin.t2.xyz;
    float  b_sign = f16tof32(pin.t0.w >> 16u);
    float3 B_vec  = cross(T, N) * (b_sign * norm_str);
    float3 T_vec  = T * norm_str;
    float3 N_ff   = pin.is_front ? N : -N;

    // Sample normal, ORM, and albedo maps
    Texture2D<float4> tex_orm = ResourceDescriptorHeap[min(tex_slots.y, TITLE_LIMIT)];
    Texture2D<float4> tex_nrm = ResourceDescriptorHeap[min(tex_slots.z, TITLE_LIMIT)];
    SamplerState      samp67  = SamplerDescriptorHeap[67];

    float2 nm_xy = mad(tex_nrm.Sample(samp67, uv).xy, 2.0f, -1.0f);
    float  nz_sq = max(asfloat(0x38d1b717u), mad(-nm_xy.x, nm_xy.x, mad(-nm_xy.y, nm_xy.y, 1.0f)));
    float  nz    = asfloat((asint(nz_sq) >> 1) + 0x1fbd1df5);
    float3 wn    = mad(nz, N_ff, mad(nm_xy.x, T_vec, nm_xy.y * B_vec));

    float3 orm = tex_orm.Sample(samp67, uv).xyz;
    float4 alb = tex_alb.Sample(samp82, uv);

    // Load material/wetness/camera constants
    uint sh_9e0, sh_t1_140, sh_640;
    ByteAddressBuffer b_9e0    = open_raw(t0, 0x09e0u, sh_9e0);
    ByteAddressBuffer b_t1_140 = open_cbv(t1, 0x0140u, sh_t1_140);
    ByteAddressBuffer b_640    = open_raw(t0, 0x0640u, sh_640);

    uint  flags_9e0 = b_9e0.Load(min(sh_9e0, GB_MAX_BYTE));
    float wet_ovr   = asfloat(b_9e0.Load(raw_addr(sh_9e0, 0x18u)));
    float3 cam_off  = asfloat(b_t1_140.Load3(raw_addr(sh_t1_140, 0xc0u)));

    float4 cb_b0 = asfloat(b_t2_000.Load4(raw_addr(sh_t2_000, 0xb0u)));
    float  fres_r = asfloat(b_t2_000.Load(raw_addr(sh_t2_000, 0x100u)));
    float  wet_k  = (wet_ovr >= 0.0f) ? wet_ovr : cb_b0.x;
    float  wet_w  = saturate(pin.t1.w + wet_k);

    wn = mad(wet_w, n_wet - wn, wn);
    float inv_wn = rsqrt(dot(wn, wn));
    wn = float3(mul_zs(wn.x, inv_wn), mul_zs(wn.y, inv_wn), mul_zs(wn.z, inv_wn));

    // Compute quad derivatives for Toksvig AA before the final alpha discard
    float3 dnx = ddx_coarse(wn);
    float3 dny = ddy_coarse(wn);

    // Grazing-angle roughness adjustment
    float3 view_v = pin.t6 + cam_off;
    float  inv_vv = rsqrt(dot(view_v, view_v));
    float3 view_n = float3(mul_zs(view_v.x, inv_vv), mul_zs(view_v.y, inv_vv), mul_zs(view_v.z, inv_vv));
    float  ndv_n  = -dot(wn, view_n);
    float  fg     = saturate(1.0f - ndv_n);
    float  fg2    = fg * fg;
    float  fg4    = fg2 * fg2;
    float  fg10   = mul_zs(fg4 * fg4, fg2);
    float  rough0 = saturate(pin.t2.w + orm.y);
    float  rough_g = mad(fg10, mad(fres_r + 1.0f, rough0, -rough0), rough0);

    // Albedo tint
    bool   flag_bit0 = (flags_9e0 & 1u) == 1u;
    float  orm_b     = flag_bit0 ? orm.z : asfloat(0x3efcfcfdu);
    float  c_bc      = cb_b0.w;
    bool   use_lum_tint = flag_bit0 && (asuint(c_bc) != 0u);
    float  tint_m    = use_lum_tint ? orm_b : c_bc;
    float3 tint_rgb  = float3(f16tof32(pin.t0.x), f16tof32(pin.t0.x >> 16u), f16tof32(pin.t0.y));

    float3 alb_out;
    if (use_lum_tint) {
        float lum = mad(asfloat(0x3d93a92au), alb.z, mad(asfloat(0x3e59999au), alb.x, asfloat(0x3f372474u) * alb.y));
        float k   = saturate(mul_zs(16.0f * c_bc, lum));
        alb_out   = mad(mad(k, tint_rgb, -alb.xyz), tint_m, alb.xyz);
    } else {
        alb_out = alb.xyz * mad(tint_m, tint_rgb - 1.0f, 1.0f);
    }

    // Alpha discard #3 (dithered when LOD <= 0, thresholded otherwise)
    float alpha_scale = asfloat(b_640.Load(raw_addr(sh_640, 0x274u)));
    float alpha_v     = saturate(mul_zs(mul_zs(cb_b0.z, alb.w), alpha_scale));
    if (lod_le0) {
        if (ign > alpha_v * 2.0f) {
            discard;
        }
    } else {
        float cutoff = asfloat(b_640.Load(raw_addr(sh_640, 0x0cu)));
        if (cutoff > alpha_v) {
            discard;
        }
    }

    // Toksvig specular AA + oct normal encode
    float tok_s = asfloat(b_6e0.Load(raw_addr(sh_6e0, 0x620u)));
    float var_n = mul_zs(mul_zs(0.15915494f, dot(dnx, dnx) + dot(dny, dny)), tok_s + 1.0f);
    float smooth_out = saturate(1.0f - (rough_g + sqrt(min(asfloat(0x3e3851ecu), var_n))));

    float inv_l1 = rcp(abs(wn.x) + abs(wn.y) + abs(wn.z));
    float ex = mul_zs(wn.x, inv_l1);
    float ey = mul_zs(wn.y, inv_l1);
    float ez = saturate(mul_zs(wn.z, -inv_l1));
    float enc_x = mad(mad(wn.x, inv_l1, (ex >= 0.0f) ? ez : -ez), 0.5f, 0.5f);
    float enc_y = mad(mad(wn.y, inv_l1, (ey >= 0.0f) ? ez : -ez), 0.5f, 0.5f);

    float inv_pw = rcp(pin.t7);
    float2 mv = float2(
        scr_half.x + (mul_zs(pin.t4.x, inv_pw) - pin.sv_pos.x),
        scr_half.y + (mul_zs(pin.t4.y, inv_pw) - pin.sv_pos.y));

    float ao = 1.0f - orm.x;
    PSOut o;
    o.rt0 = float4(alb_out, smooth_out);
    o.rt1 = float4(enc_x, enc_y, ao, ao);
    o.rt2 = mv;
    return o;
}
