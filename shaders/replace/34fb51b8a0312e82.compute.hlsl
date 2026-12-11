// 34fb51b8a0312e82, compute: indirect_diffuse_lighting:CS_ScreenProbes_TemporalResolve_ReflectiveCaustics_a911b49c_Wrapped
// Native HLSL replacement for the ScreenProbes temporal resolve + reflective caustics pass (8x4x1 threadgroup).
//
// Interface (matches the translated console compute shader):
//   - Root constants b0 space0 (8 dwords: ud[1].x = table0, ud[1].y = table1)
//   - Host descriptor table t252 space1 (slot table) and t253 (raw-view shifts) space1
//   - Static samplers s0, s1 space0
//   - Heap views (Table 0):
//       +0x02e0 raw SRV (pre/post exposure scales)
//       +0x04c0 raw SRV (previous frame exposure scale)
//       +0x0700 Texture2D<uint4>  (16x16 tile skip mask)
//       +0x0740 Texture2D<uint4>  (G-buffer material/shading flags, .y)
//       +0x0820 Texture2D<float4> (motion vectors, .xy)
//       +0x0a00 Texture2D<float4> (1x1 auto-exposure, .x)
//       +0x0ac0 Texture2D<float4> (hardware depth, .x)
//       +0x0f00 CBV (tonemap weight +0x90, RGB9E5 extra flag +0x2a0)
//       +0x0f60 CBV (tile skip mask enable pair +0x9d8)
//   - Heap views (Table 1, 29 contiguous slots +0x0000..+0x0380):
//       +0x0000 raw SRV (linear depth & view ray params +0x08..0x33, clear depth +0x38, vel scale +0x4c)
//       +0x0020 Texture2D<float4> (previous signed linear depth history)
//       +0x0040 Texture2D<float4> (current packed 2x12-bit oct normal, .xyz)
//       +0x0060 Texture2D<float4> (current reflective caustics, .xyz)
//       +0x0080 Texture2D<uint4>  (previous packed 8-bit history metadata)
//       +0x00a0 Texture2D<float4> (previous secondary/feature-A radiance history)
//       +0x00c0 Texture2D<uint4>  (current packed surface properties, .x)
//       +0x00e0 Texture2D<float4> (probe confidence .r + depth .g)
//       +0x0100 Texture2D<uint4>  (per-pixel feature flags, .y)
//       +0x0120 Texture2D<float4> (previous main indirect diffuse history)
//       +0x0140 Texture2D<uint4>  (previous half-res packed 6-5-5 history)
//       +0x0160 Texture2D<float4> (current secondary/feature-A radiance, .xyz)
//       +0x0180 Texture2D<uint4>  (current half-res packed 6-5-5 input)
//       +0x01a0 Texture2D<float4> (previous reflective caustics history)
//       +0x01c0 Texture2D<float4> (previous octahedral normal history, .rg)
//       +0x01e0 Texture2D<float4> (current main indirect diffuse, .xyz)
//       +0x0200 RWTexture2D<float4> (output signed linear depth history)
//       +0x0220 RWTexture2D<uint4>  (output packed 8-bit history metadata)
//       +0x0240 RWTexture2D<float4> (output octahedral normal history)
//       +0x0260 RWTexture2D<uint4>  (output feature-A RGB9E5 history)
//       +0x0280 RWTexture2D<uint4>  (output reflective caustics RGB9E5)
//       +0x02a0 RWTexture2D<float4> (output reflective caustics float4)
//       +0x02c0 RWTexture2D<float4> (output main indirect diffuse float4)
//       +0x02e0 RWTexture2D<uint4>  (output main indirect diffuse RGB9E5)
//       +0x0300 RWTexture2D<float4> (output feature-A resolved float4)
//       +0x0320 RWTexture2D<float4> (output feature-A float4 history)
//       +0x0340 RWTexture2D<uint4>  (output half-res packed 6-5-5 history)
//       +0x0360 CBV (previous view-projection reprojection matrix +0x1a0..0x1df)
//       +0x0380 CBV (resolution, temporal & rejection parameters)

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0) { uint4 ud[2]; };

ByteAddressBuffer table_lists : register(t252, space1);
ByteAddressBuffer view_shifts : register(t253, space1);

SamplerState s0 : register(s0, space0);
SamplerState s1 : register(s1, space0);

static const uint MAX_BYTE = 2147483584u;

static uint slot_of(uint word)
{
    return min(word, NULL_SLOT);
}

static ByteAddressBuffer open_cbv_word(uint word, out uint byte_base)
{
    bool in_heap = (word >> 31u) != 0u;
    byte_base = select(in_heap, word << 4u, 0u);
    uint slot = select(in_heap, HEAP_VIEW_SLOT, slot_of(word));
    return ResourceDescriptorHeap[slot];
}

static uint cbv_addr(uint byte_base, uint off)
{
    return min(byte_base + off, MAX_BYTE);
}

static ByteAddressBuffer open_raw_word(uint word, out uint shift)
{
    bool in_heap = (word >> 31u) != 0u;
    shift = select(in_heap, word << 4u, view_shifts.Load(min(word, 2097151u) << 2u));
    uint slot = select(in_heap, HEAP_VIEW_SLOT, slot_of(word));
    return ResourceDescriptorHeap[slot];
}

static uint raw_addr(uint shift, uint off)
{
    uint sum = shift + off;
    return min(select(sum < shift, off, sum), MAX_BYTE);
}

static Texture2D<float4> tex_f(uint word)
{
    return ResourceDescriptorHeap[slot_of(word)];
}

static Texture2D<uint4> tex_u(uint word)
{
    return ResourceDescriptorHeap[slot_of(word)];
}

static RWTexture2D<float4> rw_f(uint word)
{
    return ResourceDescriptorHeap[slot_of(word)];
}

static RWTexture2D<uint4> rw_u(uint word)
{
    return ResourceDescriptorHeap[slot_of(word)];
}

// Branchless RDNA2 v_mul_legacy_f32: 0 * Inf = 0, 0 * NaN = 0 (strict IEEE: no fast-math folding).
static float mul_zs(float a, float b)
{
    precise float r = select((a == 0.0f) | (b == 0.0f), 0.0f, a * b);
    return r;
}

// Branchless RDNA2 v_fract_f32: clamps result < 1.0f to match hardware behavior on tiny negative inputs.
static float frac_clamped(float x)
{
    float f = frac(x);
    return select(f >= 1.0f, asfloat(0x3f7fffffu), f);
}

static float3 decode_oct(float2 oct)
{
    float z = (1.0f - abs(oct.x)) - abs(oct.y);
    float t = saturate(-z);
    float y = oct.y + select(0.0f <= oct.y, -t, t);
    float x = oct.x + select(0.0f <= oct.x, -t, t);
    float inv_len = rsqrt(mad(z, z, mad(x, x, y * y)));
    return float3(mul_zs(x, inv_len), mul_zs(y, inv_len), mul_zs(inv_len, z));
}

static float2 encode_oct(float3 n)
{
    float inv_l1 = 1.0f / ((abs(n.y) + abs(n.x)) + abs(n.z));
    float wrap = saturate(mul_zs(n.z, -inv_l1));
    float py = mul_zs(n.y, inv_l1);
    float px = mul_zs(n.x, inv_l1);
    float oy = mad(n.y, inv_l1, select(0.0f <= py, wrap, -wrap));
    float ox = mad(n.x, inv_l1, select(0.0f <= px, wrap, -wrap));
    return float2(mad(ox, 0.5f, 0.5f), mad(oy, 0.5f, 0.5f));
}

static uint encode_rgb9e5(float3 rgb)
{
    float r = min(max(rgb.x, 0.0f), asfloat(0x477f8000u));
    float g = min(max(rgb.y, 0.0f), asfloat(0x477f8000u));
    float b = min(max(rgb.z, 0.0f), asfloat(0x477f8000u));
    float m = max(max(max(asfloat(0x37800000u), r), g), b);
    uint exp_bits = (asuint(m) + 0x07804000u) & 0x7f800000u;
    float scale_f = asfloat(exp_bits);
    uint ru = asuint(scale_f + r);
    uint gu = asuint(scale_f + g);
    uint bu = asuint(scale_f + b);
    uint base_e = (exp_bits << 4u) + 0x10000000u;
    return ((bu << 18u) | base_e) | (gu << 9u) | (ru & 0x1ffu);
}

static float luma709(float3 rgb)
{
    return mad(asfloat(0x3d93a92au), rgb.z,
           mad(asfloat(0x3e59999au), rgb.x,
               asfloat(0x3f372474u) * rgb.y));
}

static float3 compress_sqrt(float3 c)
{
    return select(1.0f < c, sqrt(max(c, 0.0f)), c);
}

static float3 decompress_sq(float3 c)
{
    return select(1.0f < c, c * c, c);
}

static float3 weighted_gather3(
    float4 gr, float4 gg, float4 gb,
    float w0, float w1, float w2, float w3)
{
    bool p0 = (0.0f < w0);
    bool p1 = (0.0f < w1);
    bool p2 = (0.0f < w2);
    bool p3 = (0.0f < w3);

    float r = mad(select(p2, gr.x, 0.0f), w2,
              mad(select(p3, gr.y, 0.0f), w3,
              mad(select(p0, gr.w, 0.0f), w0,
                  mul_zs(select(p1, gr.z, 0.0f), w1))));
    float g = mad(select(p2, gg.x, 0.0f), w2,
              mad(select(p3, gg.y, 0.0f), w3,
              mad(select(p0, gg.w, 0.0f), w0,
                  mul_zs(select(p1, gg.z, 0.0f), w1))));
    float b = mad(select(p2, gb.x, 0.0f), w2,
              mad(select(p3, gb.y, 0.0f), w3,
              mad(select(p0, gb.w, 0.0f), w0,
                  mul_zs(select(p1, gb.z, 0.0f), w1))));
    return float3(r, g, b);
}

static void eval_temporal_tap(
    int tx, int ty, int max_ix, int max_iy,
    float td, uint t_meta, float2 t_oct, float t_bw,
    float lin_depth, float inv_curr_d, float depth_bias, float depth_rej_scale,
    bool do_normal_rej, float motion_norm_relax, float motion_weight,
    uint surf_class, bool is_class12_stab, float3 curr_n,
    out float tap_w, out float tap_rough,
    inout float w_sum, inout float norm_stab, inout float hist_sum, inout float stab_sum)
{
    tap_w = 0.0f;
    tap_rough = 0.0f;
    if (((tx | ty) < 0) | (max_ix <= tx) | (max_iy <= ty) | (td == 0.0f)) {
        return;
    }

    float dz = td - lin_depth;
    float rel_dz = min(mul_zs(abs(dz), inv_curr_d), mul_zs(abs(dz + depth_bias), inv_curr_d));
    uint t_class = t_meta >> 6u;
    tap_rough = asfloat(0x3eaaaaabu) * float((t_meta >> 4u) & 3u);
    uint t_hist = t_meta & 15u;

    float rej = select(t_class == surf_class, saturate(mul_zs(rel_dz, depth_rej_scale)), 1.0f);

    if (do_normal_rej) {
        float3 tn = decode_oct(mad(t_oct, 2.0f, -1.0f));
        float ndot = mad(tn.z, curr_n.z, mad(tn.x, curr_n.x, mul_zs(tn.y, curr_n.y)));
        float ns = saturate(100.0f * ((asfloat(0x3c23d70au) - motion_norm_relax) + ndot));
        norm_stab = select(is_class12_stab, max(norm_stab, ns), 1.0f);
        rej = max(rej, select(0.75f > ndot, 1.0f, 0.0f));
    }

    float om_rej = 1.0f - rej;
    tap_w = mul_zs(t_bw, om_rej);
    w_sum = mad(t_bw, om_rej, w_sum);
    float dz_pen = mad(-0.5f * saturate(64.0f * rel_dz), motion_weight, 1.0f);
    hist_sum = mad(tap_w, float(t_hist), hist_sum);
    stab_sum = mad(dz_pen, tap_w, stab_sum);
}

[numthreads(8, 4, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
    const uint t0_b = (ud[1].x >> 5u) << 2u;
    const uint t1_b = (ud[1].y >> 5u) << 2u;
    const uint px = dtid.x;
    const uint py = dtid.y;
    const float fx = float(px);
    const float fy = float(py);

    uint cbv380_base;
    ByteAddressBuffer cbv380 = open_cbv_word(table_lists.Load(t1_b + 112u), cbv380_base);

    float4 dims = asfloat(cbv380.Load4(cbv_addr(cbv380_base, 0x0010u)));
    float width_f = dims.x;
    float height_f = dims.y;
    float inv_width = dims.z;
    float inv_height = dims.w;
    float width_m1 = width_f - 1.0f;
    float height_m1 = height_f - 1.0f;

    if ((width_m1 < fx) | (height_m1 < fy)) {
        return;
    }

    // Batch-load shared table 1 descriptor words (+0x000..0x060, +0x200..0x2e0) and table 0 depth/CBVs
    uint4 t1_000 = table_lists.Load4(t1_b + 0u);   // 0x000, 0x020, 0x040, 0x060
    uint4 t1_200 = table_lists.Load4(t1_b + 64u);  // 0x200, 0x220, 0x240, 0x260
    uint4 t1_280 = table_lists.Load4(t1_b + 80u);  // 0x280, 0x2a0, 0x2c0, 0x2e0
    uint  w_t0_ac0 = table_lists.Load(t0_b + 344u); // 0x0ac0 (hw depth)

    uint sh_t1_000;
    ByteAddressBuffer srv_t1_000 = open_raw_word(t1_000.x, sh_t1_000);
    RWTexture2D<float4> uav_depth = rw_f(t1_200.x);
    RWTexture2D<float4> uav_norm  = rw_f(t1_200.z);
    RWTexture2D<uint4>  uav_caust_p = rw_u(t1_280.x);
    RWTexture2D<float4> uav_caust_f = rw_f(t1_280.y);
    RWTexture2D<float4> uav_diff_f  = rw_f(t1_280.z);
    RWTexture2D<uint4>  uav_diff_p  = rw_u(t1_280.w);

    float hw_depth = tex_f(w_t0_ac0).Load(int3(px, py, 0)).x;
    uint4 cbv380_20 = cbv380.Load4(cbv_addr(cbv380_base, 0x0020u));
    uint enable_temporal = cbv380_20.x;
    uint use_rgb9e5_diff = cbv380_20.w;

    uint4 t0_f00 = table_lists.Load4(t0_b + 480u); // .x = 0x0f00, .w = 0x0f60
    uint3 t0_700 = table_lists.Load3(t0_b + 224u); // .x = 0x0700, .z = 0x0740

    bool do_clear = (hw_depth == 0.0f);
    if (!do_clear) {
        uint cbvf60_base;
        ByteAddressBuffer cbvf60 = open_cbv_word(t0_f00.w, cbvf60_base);
        uint2 mask_en = cbvf60.Load2(cbv_addr(cbvf60_base, 0x09d8u));
        if ((mask_en.x != 0u) & (mask_en.y != 0u)) {
            do_clear = (tex_u(t0_700.x).Load(int3(px >> 4u, py >> 4u, 0)).x != 0u);
        }
    }

    if (do_clear) {
        if (use_rgb9e5_diff != 0u) {
            uav_diff_p[uint2(px, py)] = uint4(0u, 0u, 0u, 0u);
            uav_caust_p[uint2(px, py)] = uint4(0u, 0u, 0u, 0u);
        } else {
            uav_diff_f[uint2(px, py)] = float4(0.0f, 0.0f, 0.0f, 0.0f);
            uav_caust_f[uint2(px, py)] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        float clear_depth = asfloat(srv_t1_000.Load(raw_addr(sh_t1_000, 0x0038u)));
        uav_depth[uint2(px, py)] = float4(clear_depth, clear_depth, clear_depth, clear_depth);
        uav_norm[uint2(px, py)] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    // Batch-load remaining active-path Table 1 descriptor words (+0x080..0x1e0, +0x300..0x360)
    uint4 t1_080 = table_lists.Load4(t1_b + 16u); // 0x080, 0x0a0, 0x0c0, 0x0e0
    uint4 t1_100 = table_lists.Load4(t1_b + 32u); // 0x100, 0x120, 0x140, 0x160
    uint4 t1_180 = table_lists.Load4(t1_b + 48u); // 0x180, 0x1a0, 0x1c0, 0x1e0
    uint4 t1_300 = table_lists.Load4(t1_b + 96u); // 0x300, 0x320, 0x340, 0x360

    // Current pixel UV and G-buffer loads
    float2 uv = float2(
        saturate(mul_zs(inv_width, fx + 0.5f)),
        saturate(mul_zs(inv_height, fy + 0.5f)));
    float ndc_x = mad(uv.x, 2.0f, -1.0f);
    float ndc_y = mad(uv.y, -2.0f, 1.0f);

    float3 norm_rgb = tex_f(t1_000.z).Load(int3(px, py, 0)).xyz;
    uint surf_props = tex_u(t1_080.z).Load(int3(px, py, 0)).x;
    uint mat_flags = tex_u(t0_700.z).Load(int3(px, py, 0)).y;
    float3 curr_diff_raw = tex_f(t1_180.w).Load(int3(px, py, 0)).xyz;

    uint sh_t0_2e0;
    ByteAddressBuffer srv_t0_2e0 = open_raw_word(table_lists.Load(t0_b + 92u), sh_t0_2e0);
    float2 exp_pair = asfloat(srv_t0_2e0.Load2(min(sh_t0_2e0, MAX_BYTE)));
    float exp_in = exp_pair.x;
    float exp_out = exp_pair.y;

    float4 cam0 = asfloat(srv_t1_000.Load4(raw_addr(sh_t1_000, 0x0008u)));
    float4 cam1 = asfloat(srv_t1_000.Load4(raw_addr(sh_t1_000, 0x0018u)));
    float3 cam2 = asfloat(srv_t1_000.Load3(raw_addr(sh_t1_000, 0x0028u)));
    float2 vel_scale = asfloat(srv_t1_000.Load2(raw_addr(sh_t1_000, 0x004cu)));

    // Linear depth & current view/world-relative position
    float lin_depth = mul_zs(cam0.x, 1.0f / ((cam0.y + 1.0f) - hw_depth));
    float ray_x = mad(cam0.z, ndc_x, mad(cam0.w, ndc_y, cam1.x));
    float ray_y = mad(cam1.y, ndc_x, mad(cam1.z, ndc_y, cam1.w));
    float ray_z = mad(cam2.x, ndc_x, mad(ndc_y, cam2.y, cam2.z));
    float3 curr_pos = float3(
        mul_zs(ray_x, lin_depth),
        mul_zs(ray_y, lin_depth),
        mul_zs(ray_z, lin_depth));

    // Unpack 2x12-bit octahedral normal from 3x8-bit UNORM
    uint packed_n = (uint(255.0f * norm_rgb.z) << 16u)
                  | (uint(255.0f * norm_rgb.y) << 8u)
                  |  uint(255.0f * norm_rgb.x);
    float3 curr_n = decode_oct(float2(
        mad(asfloat(0x3a000801u), float(packed_n & 0xfffu), -1.0f),
        mad(asfloat(0x3a000801u), float((packed_n >> 12u) & 0xfffu), -1.0f)));

    // Surface properties & material class (branchless)
    float rough3_f = float((surf_props >> 4u) & 7u);
    float curr_rough = asfloat(0x3e124925u) * rough3_f;
    bool prop_bit7 = ((surf_props >> 7u) & 1u) == 1u;
    float hist_factor = asfloat(0x3d888889u) * float(surf_props & 15u);

    uint low3 = mat_flags & 7u;
    uint low2 = mat_flags & 3u;
    bool is_mat_class1 = (low2 == 1u);
    uint surf_class = select(is_mat_class1, 1u,
                      select(low3 == 2u, 2u,
                      select((low3 == 3u) | (((mat_flags >> 6u) & 1u) != 0u), 3u, 0u)));

    float3 resolved_diff = float3(
        mul_zs(exp_in, curr_diff_raw.x),
        mul_zs(exp_in, curr_diff_raw.y),
        mul_zs(exp_in, curr_diff_raw.z));

    // Motion vector reprojection
    float2 vel = tex_f(table_lists.Load(t0_b + 260u)).SampleLevel(s0, uv, 0.0f).xy;
    float2 prev_uv = float2(mad(vel_scale.x, vel.x, uv.x), mad(vel_scale.y, vel.y, uv.y));
    float prev_px_f = mad(width_f, prev_uv.x, -0.5f);
    float prev_py_f = mad(height_f, prev_uv.y, -0.5f);
    float2 prev_gather_uv = float2(
        mul_zs(inv_width, floor(prev_px_f) + 1.0f),
        mul_zs(inv_height, floor(prev_py_f) + 1.0f));

    // Temporal outputs (defaults when temporal disabled or off-screen)
    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
    float blend_alpha = 0.0f;
    float hist_factor_scaled = 1.0f;
    int hist_count_out = 1;
    float neg_max_prev_depth = asfloat(0x80000000u);
    float prev_exp_scale = 0.0f;

    float prev_ndc_x = mad(prev_uv.x, 2.0f, -1.0f);
    float prev_ndc_y = mad(prev_uv.y, -2.0f, 1.0f);
    if ((enable_temporal != 0u) & (abs(prev_ndc_x) < 1.0f) & (abs(prev_ndc_y) < 1.0f)) {
        Texture2D<float4> tex_prev_norm = tex_f(t1_180.z);
        float4 prev_d_raw = tex_f(t1_000.y).GatherRed(s0, prev_gather_uv);
        float4 prev_nx_g = tex_prev_norm.GatherRed(s0, prev_gather_uv);
        float4 prev_ny_g = tex_prev_norm.GatherGreen(s0, prev_gather_uv);
        uint4 prev_meta_g = tex_u(t1_080.x).GatherRed(s0, prev_gather_uv);

        // Static-scene camera reprojection vs motion vector distance
        uint cbv360_base;
        ByteAddressBuffer cbv360 = open_cbv_word(t1_300.w, cbv360_base);
        float4 mr0 = asfloat(cbv360.Load4(cbv_addr(cbv360_base, 0x01a0u)));
        float4 mr1 = asfloat(cbv360.Load4(cbv_addr(cbv360_base, 0x01b0u)));
        float4 mr2 = asfloat(cbv360.Load4(cbv_addr(cbv360_base, 0x01c0u)));
        float4 mr3 = asfloat(cbv360.Load4(cbv_addr(cbv360_base, 0x01d0u)));

        float clip_x = mad(mr2.x, curr_pos.z, mad(mr1.x, curr_pos.y, mul_zs(mr0.x, curr_pos.x))) + mr3.x;
        float clip_y = mad(mr2.y, curr_pos.z, mad(mr1.y, curr_pos.y, mul_zs(mr0.y, curr_pos.x))) + mr3.y;
        float clip_w = mad(mr2.w, curr_pos.z, mad(mr1.w, curr_pos.y, mul_zs(mr0.w, curr_pos.x))) + mr3.w;
        float inv_cw = 1.0f / clip_w;
        float static_uv_y = mad(mul_zs(clip_y, inv_cw), -0.5f, 0.5f);
        float du = mad(-0.5f, mul_zs(clip_x, inv_cw), prev_uv.x - 0.5f);
        float dv = prev_uv.y - static_uv_y;
        float motion_diff = sqrt(mad(dv, dv, du * du));

        float4 prev_d = abs(prev_d_raw);
        float max_prev_depth = max(max(max(prev_d.w, prev_d.z), prev_d.x), prev_d.y);
        float fy_frac = frac_clamped(prev_py_f);
        float fx_frac = frac_clamped(prev_px_f);
        float motion_weight = saturate(asfloat(0x4479ffffu) * motion_diff);

        float2 cbv_108 = asfloat(cbv380.Load2(cbv_addr(cbv380_base, 0x0108u)));
        float depth_rej_static = asfloat(cbv380.Load(cbv_addr(cbv380_base, 0x007cu)));
        float depth_rej_scale = select(0.5f < motion_weight, cbv_108.x, depth_rej_static);
        float depth_bias = cbv_108.y;

        uint3 cbv_84 = cbv380.Load3(cbv_addr(cbv380_base, 0x0084u));
        int max_frames_0 = asint(cbv_84.x);
        int max_frames_1 = asint(cbv_84.y);
        float normal_rej_param = asfloat(cbv_84.z);
        bool do_normal_rej = !(normal_rej_param <= 0.0f);
        bool is_class12_stab = (surf_class - 1u) < 2u;
        float motion_norm_relax = mul_zs(normal_rej_param, saturate(250.0f * motion_diff));

        int ix = int(prev_px_f);
        int iy = int(prev_py_f);
        int max_ix = int(width_m1);
        int max_iy = int(height_m1);
        float om_fx = 1.0f - fx_frac;
        float om_fy = 1.0f - fy_frac;
        float inv_curr_d = 1.0f / max(asfloat(0x3727c5acu), lin_depth);

        float w_sum = 0.0f;
        float norm_stab = 0.0f;
        float hist_sum = 0.0f;
        float stab_sum = 0.0f;
        float tap_r0, tap_r1, tap_r2, tap_r3;

        eval_temporal_tap(ix,     iy,     max_ix, max_iy, prev_d.w, prev_meta_g.w, float2(prev_nx_g.w, prev_ny_g.w),
                          mul_zs(om_fy, om_fx),   lin_depth, inv_curr_d, depth_bias, depth_rej_scale,
                          do_normal_rej, motion_norm_relax, motion_weight, surf_class, is_class12_stab, curr_n,
                          w0, tap_r0, w_sum, norm_stab, hist_sum, stab_sum);
        eval_temporal_tap(ix + 1, iy,     max_ix, max_iy, prev_d.z, prev_meta_g.z, float2(prev_nx_g.z, prev_ny_g.z),
                          mul_zs(om_fy, fx_frac), lin_depth, inv_curr_d, depth_bias, depth_rej_scale,
                          do_normal_rej, motion_norm_relax, motion_weight, surf_class, is_class12_stab, curr_n,
                          w1, tap_r1, w_sum, norm_stab, hist_sum, stab_sum);
        eval_temporal_tap(ix,     iy + 1, max_ix, max_iy, prev_d.x, prev_meta_g.x, float2(prev_nx_g.x, prev_ny_g.x),
                          mul_zs(om_fx, fy_frac), lin_depth, inv_curr_d, depth_bias, depth_rej_scale,
                          do_normal_rej, motion_norm_relax, motion_weight, surf_class, is_class12_stab, curr_n,
                          w2, tap_r2, w_sum, norm_stab, hist_sum, stab_sum);
        eval_temporal_tap(ix + 1, iy + 1, max_ix, max_iy, prev_d.y, prev_meta_g.y, float2(prev_nx_g.y, prev_ny_g.y),
                          mul_zs(fy_frac, fx_frac), lin_depth, inv_curr_d, depth_bias, depth_rej_scale,
                          do_normal_rej, motion_norm_relax, motion_weight, surf_class, is_class12_stab, curr_n,
                          w3, tap_r3, w_sum, norm_stab, hist_sum, stab_sum);

        bool has_history = (0.0f < w_sum);
        int avg_hist_plus1 = 1;
        float stab_factor = 1.0f;
        if (has_history) {
            precise float inv_ws = 1.0f / w_sum;
            avg_hist_plus1 = int(mad(hist_sum, inv_ws, 0.5f)) + 1;
            stab_factor = mul_zs(mul_zs(stab_sum, inv_ws), norm_stab);
            w0 = mul_zs(w0, inv_ws);
            w1 = mul_zs(w1, inv_ws);
            w2 = mul_zs(w2, inv_ws);
            w3 = mul_zs(w3, inv_ws);
        }

        uint sh_t0_4c0;
        ByteAddressBuffer srv_t0_4c0 = open_raw_word(table_lists.Load(t0_b + 152u), sh_t0_4c0);
        prev_exp_scale = asfloat(srv_t0_4c0.Load(min(sh_t0_4c0, MAX_BYTE)));

        Texture2D<float4> tex_prev_diff = tex_f(t1_100.y);
        float4 pd_r = tex_prev_diff.GatherRed(s1, prev_gather_uv);
        float4 pd_g = tex_prev_diff.GatherGreen(s1, prev_gather_uv);
        float4 pd_b = tex_prev_diff.GatherBlue(s1, prev_gather_uv);
        float3 prev_diff_sum = weighted_gather3(pd_r, pd_g, pd_b, w0, w1, w2, w3);
        float3 prev_diff = float3(
            mul_zs(prev_exp_scale, prev_diff_sum.x),
            mul_zs(prev_exp_scale, prev_diff_sum.y),
            mul_zs(prev_exp_scale, prev_diff_sum.z));

        // Probe confidence bilateral sample
        Texture2D<float4> tex_probe = tex_f(t1_080.w);
        float4 probe_d = tex_probe.GatherGreen(s1, uv);
        float3 cbv_200 = asfloat(cbv380.Load3(cbv_addr(cbv380_base, 0x0200u)));
        float cf_x = frac_clamped(mad(cbv_200.x, uv.x, -0.5f));
        float cf_y = frac_clamped(mad(cbv_200.y, uv.y, -0.5f));
        float om_cfx = 1.0f - cf_x;
        float om_cfy = 1.0f - cf_y;
        float inv_d_probe = 1.0f / max(asfloat(0x3a83126fu), lin_depth);

        float pw0 = select(asfloat(0x3d4ccccdu) > mul_zs(abs(probe_d.x - lin_depth), inv_d_probe), mul_zs(cf_y, om_cfx), 0.0f);
        float pw1 = select(asfloat(0x3d4ccccdu) > mul_zs(abs(probe_d.y - lin_depth), inv_d_probe), mul_zs(cf_x, cf_y), 0.0f);
        float pw2 = select(asfloat(0x3d4ccccdu) > mul_zs(abs(probe_d.z - lin_depth), inv_d_probe), mul_zs(cf_x, om_cfy), 0.0f);
        float pw3 = select(asfloat(0x3d4ccccdu) > mul_zs(abs(probe_d.w - lin_depth), inv_d_probe), mul_zs(om_cfx, om_cfy), 0.0f);

        float probe_conf = 1.0f;
        if ((0.0f < pw0) | (0.0f < pw1) | (0.0f < pw2) | (0.0f < pw3)) {
            float4 pc = tex_probe.GatherRed(s1, uv);
            float pw_sum = (pw0 + pw1) + (pw2 + pw3);
            float pc_num = mad(pc.z, pw2, mad(pc.w, pw3, mad(pc.x, pw0, mul_zs(pc.y, pw1))));
            probe_conf = mul_zs(pc_num, 1.0f / pw_sum);
        }

        // Roughness & probe confidence rejection
        float2 rough_bounds = asfloat(cbv380.Load2(cbv_addr(cbv380_base, 0x00b8u)));
        float enable_conf_rej = asfloat(cbv380.Load(cbv_addr(cbv380_base, 0x00dcu)));
        float prev_rough = mad(tap_r2, w2, mad(tap_r3, w3, mad(tap_r0, w0, mul_zs(tap_r1, w1))));
        float pc_sat = saturate(probe_conf);
        float pc2 = pc_sat * pc_sat;
        float pc4 = pc2 * pc2;
        float rough_weight = mad(cbv_200.z, curr_rough - 1.0f, 1.0f);
        float inv_rdiff = 1.0f / (rough_bounds.x - rough_bounds.y);
        inv_rdiff = select(asuint(inv_rdiff) == 0xff800000u, asfloat(0x7f800000u), inv_rdiff);
        float rough_diff_factor = saturate(mul_zs(inv_rdiff, abs(curr_rough - prev_rough) - rough_bounds.y));

        bool apply_conf_rej = has_history
                           & (enable_conf_rej > 0.0f)
                           & ((mat_flags & 23u) != 3u)
                           & (low3 != 5u)
                           & (!prop_bit7);
        float eff_stab = select(apply_conf_rej,
                                mul_zs(mul_zs(mul_zs(pc4, stab_factor), rough_diff_factor), rough_weight),
                                stab_factor);

        bool is_class1_or_2 = is_mat_class1 | (low3 == 2u);
        if (is_class1_or_2) {
            float2 boost = asfloat(cbv380.Load2(cbv_addr(cbv380_base, 0x0190u)));
            hist_factor = select(boost.x > 0.0f, mad(boost.y, 1.0f - hist_factor, hist_factor), hist_factor);
        }

        float hist_scale = asfloat(cbv380.Load(cbv_addr(cbv380_base, 0x01e8u)));
        hist_factor_scaled = mul_zs(hist_scale, hist_factor);
        float hc_f = max(1.0f, mul_zs(hist_scale, mul_zs(16.0f * eff_stab, hist_factor)));
        hist_count_out = select(has_history, min(int(hc_f), avg_hist_plus1), 1);

        int eff_frames = min(select(is_class1_or_2, max_frames_1, max_frames_0), hist_count_out);
        blend_alpha = 1.0f - (1.0f / float(eff_frames));

        // Perceptual sqrt-space temporal blend for main diffuse
        float3 c_prev = compress_sqrt(prev_diff);
        float3 c_curr = compress_sqrt(resolved_diff);
        float3 c_blend = mad(c_prev - c_curr, blend_alpha, c_curr);
        resolved_diff = decompress_sq(c_blend);
        neg_max_prev_depth = 0.0f - max_prev_depth;
    }

    // Store main indirect diffuse output
    float3 out_diff = float3(
        mul_zs(exp_out, resolved_diff.x),
        mul_zs(exp_out, resolved_diff.y),
        mul_zs(exp_out, resolved_diff.z));
    uint feat_flags = tex_u(t1_100.x).Load(int3(px, py, 0)).y;
    bool has_feat_a = ((feat_flags >> 2u) & 1u) == 1u;
    bool has_caustics = (feat_flags & 8u) != 0u;

    if (use_rgb9e5_diff != 0u) {
        uint pd = encode_rgb9e5(out_diff);
        uav_diff_p[uint2(px, py)] = uint4(pd, pd, pd, pd);
    } else {
        uav_diff_f[uint2(px, py)] = float4(out_diff, 0.0f);
    }

    // Ray alignment factor between current & previous frame rays + history stores
    float3 pb0 = asfloat(cbv380.Load3(cbv_addr(cbv380_base, 0x0150u)));
    float3 pb1 = asfloat(cbv380.Load3(cbv_addr(cbv380_base, 0x0160u)));
    float3 pb2 = asfloat(cbv380.Load3(cbv_addr(cbv380_base, 0x0170u)));

    float3 prev_vec = float3(
        mul_zs(neg_max_prev_depth, mad(pb0.x, prev_ndc_x, mad(pb0.y, prev_ndc_y, pb0.z))),
        mul_zs(neg_max_prev_depth, mad(pb1.x, prev_ndc_x, mad(pb1.y, prev_ndc_y, pb1.z))),
        mul_zs(neg_max_prev_depth, mad(pb2.x, prev_ndc_x, mad(pb2.y, prev_ndc_y, pb2.z))));
    float inv_pl = rsqrt(mad(prev_vec.z, prev_vec.z, mad(prev_vec.x, prev_vec.x, prev_vec.y * prev_vec.y)));
    float3 prev_dir = float3(
        mul_zs(inv_pl, prev_vec.x),
        mul_zs(inv_pl, prev_vec.y),
        mul_zs(inv_pl, prev_vec.z));

    float inv_cl = rsqrt(mad(curr_pos.z, curr_pos.z, mad(curr_pos.y, curr_pos.y, curr_pos.x * curr_pos.x)));
    float cd_nx = mul_zs(inv_cl, -curr_pos.x);
    float cd_y = mul_zs(inv_cl, curr_pos.y);
    float cd_z = mul_zs(inv_cl, curr_pos.z);
    float ray_dot = mad(-cd_z, prev_dir.z, mad(cd_nx, prev_dir.x, -mul_zs(cd_y, prev_dir.y)));
    float ray_align = saturate(asfloat(0x4348000du) * (ray_dot + asfloat(0xbf7eb852u)));

    float signed_depth = mul_zs(select(has_feat_a, -1.0f, 1.0f), lin_depth);
    float2 enc_n = encode_oct(curr_n);
    uint packed_meta = (surf_class << 6u)
                     | (uint(asfloat(0x3edb6db8u) * rough3_f) << 4u)
                     | uint(min(15, hist_count_out));

    uav_depth[uint2(px, py)] = float4(signed_depth, signed_depth, signed_depth, signed_depth);
    uav_norm[uint2(px, py)] = float4(enc_n.x, enc_n.y, 0.0f, 0.0f);
    rw_u(t1_200.y)[uint2(px, py)] = uint4(packed_meta, packed_meta, packed_meta, packed_meta);

    // Shared tonemap/packing parameters for Feature A and Reflective Caustics
    uint cbvf00_base;
    ByteAddressBuffer cbvf00 = open_cbv_word(t0_f00.x, cbvf00_base);
    uint use_rgb9e5_extra = cbvf00.Load(cbv_addr(cbvf00_base, 0x02a0u));

    float tm_k = 0.0f;
    if (has_feat_a | (has_caustics & (0.0f < blend_alpha))) {
        float auto_exp = tex_f(table_lists.Load(t0_b + 320u)).Load(int3(0, 0, 0)).x;
        float tm_scale = asfloat(cbvf00.Load(cbv_addr(cbvf00_base, 0x0090u)));
        tm_k = mul_zs(tm_scale, auto_exp);
    }

    // Secondary / Feature-A temporal resolve
    if (has_feat_a) {
        float3 curr_a_raw = tex_f(t1_100.w).Load(int3(px, py, 0)).xyz;
        float3 curr_a = float3(
            mul_zs(exp_in, curr_a_raw.x),
            mul_zs(exp_in, curr_a_raw.y),
            mul_zs(exp_in, curr_a_raw.z));
        float inv_ad = 1.0f / mad(tm_k, luma709(curr_a), 1.0f);
        float3 tm_a = float3(
            mul_zs(inv_ad, curr_a.x),
            mul_zs(inv_ad, curr_a.y),
            mul_zs(inv_ad, curr_a.z));

        if (0.0f < blend_alpha) {
            Texture2D<float4> tex_prev_a = tex_f(t1_080.y);
            float4 pa_r = tex_prev_a.GatherRed(s1, prev_gather_uv);
            float4 pa_g = tex_prev_a.GatherGreen(s1, prev_gather_uv);
            float4 pa_b = tex_prev_a.GatherBlue(s1, prev_gather_uv);
            float3 pa_sum = weighted_gather3(pa_r, pa_g, pa_b, w0, w1, w2, w3);
            float3 prev_a = float3(
                mul_zs(prev_exp_scale, pa_sum.x),
                mul_zs(prev_exp_scale, pa_sum.y),
                mul_zs(prev_exp_scale, pa_sum.z));
            float inv_pad = 1.0f / mad(luma709(prev_a), tm_k, 1.0f);
            float blend_a = mul_zs(mul_zs(blend_alpha, hist_factor_scaled), ray_align);
            tm_a = mad(mad(prev_a, inv_pad, -tm_a), blend_a, tm_a);
        }

        float inv_arev = 1.0f / mad(-luma709(tm_a), tm_k, 1.0f);
        float3 out_a = float3(
            mul_zs(exp_out, mul_zs(inv_arev, tm_a.x)),
            mul_zs(exp_out, mul_zs(inv_arev, tm_a.y)),
            mul_zs(exp_out, mul_zs(inv_arev, tm_a.z)));

        if (use_rgb9e5_extra != 0u) {
            uint pa = encode_rgb9e5(out_a);
            rw_u(t1_200.w)[uint2(px, py)] = uint4(pa, pa, pa, pa);
        } else {
            rw_f(t1_300.y)[uint2(px, py)] = float4(out_a, 0.0f);
        }
        rw_f(t1_300.x)[uint2(px, py)] = float4(out_a, 0.0f);
    }

    // Reflective caustics temporal resolve (unified store: encode_rgb9e5(0) == 0u)
    float3 out_c = float3(0.0f, 0.0f, 0.0f);
    if (has_caustics) {
        float3 curr_c_raw = tex_f(t1_000.w).Load(int3(px, py, 0)).xyz;
        float3 curr_c = float3(
            mul_zs(exp_in, curr_c_raw.x),
            mul_zs(exp_in, curr_c_raw.y),
            mul_zs(exp_in, curr_c_raw.z));

        if (0.0f < blend_alpha) {
            Texture2D<float4> tex_prev_c = tex_f(t1_180.y);
            float4 pc_g = tex_prev_c.GatherGreen(s1, prev_gather_uv);
            float4 pc_r = tex_prev_c.GatherRed(s1, prev_gather_uv);
            float4 pc_b = tex_prev_c.GatherBlue(s1, prev_gather_uv);

            float m0 = select(((pc_g.w + pc_r.w) + pc_b.w) > 0.0f, 1.0f, 0.0f);
            float m1 = select(((pc_g.z + pc_r.z) + pc_b.z) > 0.0f, 1.0f, 0.0f);
            float m2 = select(((pc_g.x + pc_r.x) + pc_b.x) > 0.0f, 1.0f, 0.0f);
            float m3 = select(((pc_g.y + pc_r.y) + pc_b.y) > 0.0f, 1.0f, 0.0f);

            float cw0 = mul_zs(m0, w0);
            float cw1 = mul_zs(m1, w1);
            float cw2 = mul_zs(m2, w2);
            float cw3 = mul_zs(m3, w3);

            float3 pc_sum = weighted_gather3(pc_r, pc_g, pc_b, cw0, cw1, cw2, cw3);
            float inv_cws = 1.0f / (mad(m0, w0, cw1) + mad(m2, w2, cw3));
            float3 prev_c = float3(
                mul_zs(pc_sum.x, inv_cws),
                mul_zs(pc_sum.y, inv_cws),
                mul_zs(pc_sum.z, inv_cws));

            float inv_cd = 1.0f / mad(tm_k, luma709(curr_c), 1.0f);
            float3 tm_c = float3(
                mul_zs(inv_cd, curr_c.x),
                mul_zs(inv_cd, curr_c.y),
                mul_zs(inv_cd, curr_c.z));

            if ((0.0f < prev_c.x) | (0.0f < prev_c.y) | (0.0f < prev_c.z)) {
                float blend_c = mul_zs(mul_zs(blend_alpha, hist_factor_scaled), ray_align);
                float3 pcs = float3(
                    mul_zs(prev_exp_scale, prev_c.x),
                    mul_zs(prev_exp_scale, prev_c.y),
                    mul_zs(prev_exp_scale, prev_c.z));
                float inv_pcd = 1.0f / mad(luma709(pcs), tm_k, 1.0f);
                tm_c = mad(mad(pcs, inv_pcd, -tm_c), blend_c, tm_c);
            }

            float inv_crev = 1.0f / mad(-luma709(tm_c), tm_k, 1.0f);
            curr_c = float3(
                mul_zs(inv_crev, tm_c.x),
                mul_zs(inv_crev, tm_c.y),
                mul_zs(inv_crev, tm_c.z));
        }

        out_c = float3(
            mul_zs(exp_out, curr_c.x),
            mul_zs(exp_out, curr_c.y),
            mul_zs(exp_out, curr_c.z));
    }

    if (use_rgb9e5_extra != 0u) {
        uint pc = encode_rgb9e5(out_c);
        uav_caust_p[uint2(px, py)] = uint4(pc, pc, pc, pc);
    } else {
        uav_caust_f[uint2(px, py)] = float4(out_c, 0.0f);
    }

    // Half-resolution packed 6-5-5 temporal resolve (even pixels only)
    if (((px | py) & 1u) == 0u) {
        uint hx = px >> 1u;
        uint hy = py >> 1u;
        uint curr_h = tex_u(t1_180.x).Load(int3(hx, hy, 0)).x;
        float h0 = saturate(asfloat(0x3c820821u) * float(curr_h & 63u));
        float h1 = saturate(asfloat(0x3d042108u) * float((curr_h >> 6u) & 31u));
        float h2 = saturate(asfloat(0x3d042108u) * float((curr_h >> 11u) & 31u));

        if ((saturate(prev_uv.x) == prev_uv.x) & (saturate(prev_uv.y) == prev_uv.y)) {
            uint phx = uint(round(0.5f * prev_px_f));
            uint phy = uint(round(0.5f * prev_py_f));
            uint prev_h = tex_u(t1_100.z).Load(int3(phx, phy, 0)).x;
            float ph0 = saturate(asfloat(0x3c820821u) * float(prev_h & 63u));
            float ph1 = saturate(asfloat(0x3d042108u) * float((prev_h >> 6u) & 31u));
            float ph2 = saturate(asfloat(0x3d042108u) * float((prev_h >> 11u) & 31u));
            h0 = mad(ph0 - h0, blend_alpha, h0);
            h1 = mad(ph1 - h1, blend_alpha, h1);
            h2 = mad(ph2 - h2, blend_alpha, h2);
        }

        uint out_h = (uint(31.0f * saturate(h2)) << 11u)
                   | (uint(31.0f * saturate(h1)) << 6u)
                   |  uint(63.0f * saturate(h0));
        rw_u(t1_300.z)[uint2(hx, hy)] = uint4(out_h, out_h, out_h, out_h);
    }
}
