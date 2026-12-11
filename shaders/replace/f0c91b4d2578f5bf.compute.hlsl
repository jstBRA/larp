// f0c91b4d2578f5bf, compute: tiled_lighting:CS_GenerateMaterialMasks_5305082e_Wrapped.
//
// Native Wave32 [numthreads(64, 1, 1)] replacement for the console Wave64 8x8-tile
// G-buffer material classification, reflection normal/roughness packing, and RT reflection
// eligibility mask generator.
//
// Interface (matches the translated console shader):
//   - User data b0 space0 (8 dwords):
//       ud[1].x = table0 byte offset * 8  (user_data 4, root param 0)
//       ud[1].y = table1 byte offset * 8  (user_data 5, root param 1)
//       ud[1].z = root constant dword 0   (user_data 6, root param 2)
//   - Host descriptor table list t252 space1 (slot table) and t253 (raw-view shifts) space1
//   - Static sampler s0 space0 (wrap linear mip, used for eye detail normal SampleLevel)
//
// Wave64 -> Wave32 equivalence (ZERO barriers, ZERO groupshared memory):
//   - Threads 0..63 decode via 2D Morton order into an 8x8 pixel tile, placing each 2x2 pixel
//     quad in 4 consecutive lanes (4k..4k+3). Under [WaveSize(32)], Wave 0 owns the top 8 quads
//     (lanes 0..31) and Wave 1 owns the bottom 8 quads (lanes 32..63).
//   - Console early-out (0x01fc s_bcnt1_i32_b64): waves never exchange data across the 32-lane
//     boundary, so each Wave32 early-exits independently via WaveActiveAnyTrue(!skip).
//   - Console 0x28e4..0x2900 (buffer_load_dword + v_readfirstlane_b32): loads a uniform constant
//     buffer dword at fixed offset 0x5f0 of t0+0x300 (no idxen/offen), needing no broadcast.
//   - Console 0x2e2c..0x2e5c (quad_perm:[1,0,3,2] and [2,3,0,1]): strictly intra-quad 2x2 OR
//     reductions inside each Wave32 via WaveReadLaneAt(..., lane ^ 1u) and lane ^ 2u.

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0) {
    uint4 ud[2];
};

ByteAddressBuffer t_views  : register(t252, space1);
ByteAddressBuffer t_shifts : register(t253, space1);
SamplerState      s0      : register(s0, space0);

static const uint MAX_BYTE    = 2147483584u;
static const uint MAX_ELEMENT = 134217727u;

static const uint MAT_FLAGS[32] = {
    0x00000u, // 0
    0x00001u, // 1
    0x00004u, // 2
    0x00002u, // 3
    0x00040u, // 4
    0x00010u, // 5
    0x00080u, // 6
    0x00008u, // 7
    0x01000u, // 8
    0x00200u, // 9
    0x04000u, // 10
    0x08000u, // 11
    0x18000u, // 12
    0x00005u, // 13
    0x08001u, // 14
    0x18001u, // 15
    0x00003u, // 16
    0x01001u, // 17
    0x0000cu, // 18
    0x0002cu, // 19
    0x0000au, // 20
    0x00422u, // 21
    0x00622u, // 22
    0x00240u, // 23
    0x08040u, // 24
    0x08200u, // 25
    0x21000u, // 26
    0x21010u, // 27
    0x40000u, // 28
    0x02020u, // 29
    0x00000u, // 30
    0x00000u  // 31
};

// -----------------------------------------------------------------------------
// Descriptor table & heap access helpers (t252 slot table + t253 raw-view shifts, dual-heap safe)
// -----------------------------------------------------------------------------

static uint load_slot(uint byte_addr) {
    return t_views.Load((byte_addr >> 5u) << 2u);
}

static ByteAddressBuffer open_cbv(uint base, uint off, out uint shift) {
    uint word    = load_slot(base + off);
    bool in_heap = (word >> 31u) != 0u;
    shift        = select(in_heap, word << 4u, 0u);
    uint slot    = select(in_heap, HEAP_VIEW_SLOT, min(word, NULL_SLOT));
    return ResourceDescriptorHeap[slot];
}

static ByteAddressBuffer open_raw(uint base, uint off, out uint shift) {
    uint word    = load_slot(base + off);
    bool in_heap = (word >> 31u) != 0u;
    shift        = select(in_heap, word << 4u, t_shifts.Load(min(word, 2097151u) << 2u));
    uint slot    = select(in_heap, HEAP_VIEW_SLOT, min(word, NULL_SLOT));
    return ResourceDescriptorHeap[slot];
}

static uint cbv_addr(uint shift, uint off) {
    return min(shift + off, MAX_BYTE);
}

static uint raw_addr(uint shift, uint off) {
    uint at = off + shift;
    return min(select(at < shift, off, at), MAX_BYTE);
}

static Texture2D<float4> open_tex2d_f(uint base, uint off) {
    return ResourceDescriptorHeap[min(load_slot(base + off), NULL_SLOT)];
}

static Texture2D<uint4> open_tex2d_u(uint base, uint off) {
    return ResourceDescriptorHeap[min(load_slot(base + off), NULL_SLOT)];
}

static Buffer<float4> open_tbuf_f(uint base, uint off) {
    return ResourceDescriptorHeap[min(load_slot(base + off), NULL_SLOT)];
}

static RWTexture2D<float4> open_uav2d_f(uint base, uint off) {
    return ResourceDescriptorHeap[min(load_slot(base + off), NULL_SLOT)];
}

static RWTexture2D<uint4> open_uav2d_u(uint base, uint off) {
    return ResourceDescriptorHeap[min(load_slot(base + off), NULL_SLOT)];
}

// -----------------------------------------------------------------------------
// Exact RDNA2 math helpers
// -----------------------------------------------------------------------------

static float mul_zs(float a, float b) {
    return select(or(a == 0.0f, b == 0.0f), 0.0f, a * b);
}

static float3 mul_zs3(float3 v, float s) {
    return float3(mul_zs(v.x, s), mul_zs(v.y, s), mul_zs(v.z, s));
}

static float rcp_pos_inf(float x) {
    float r = rcp(x);
    return select(isinf(r), abs(r), r);
}

static float frac_lt1(float x) {
    float f = frac(x);
    return select(f >= 1.0f, asfloat(0x3f7fffffu), f);
}

static float3 normalize_zs(float3 v) {
    float inv_l = rsqrt(mad(v.z, v.z, mad(v.x, v.x, mul_zs(v.y, v.y))));
    return mul_zs3(v, inv_l);
}

static float3 decode_oct12(float3 enc) {
    uint b0  = (uint)(255.0f * enc.x);
    uint b1  = (uint)(255.0f * enc.y);
    uint b2  = (uint)(255.0f * enc.z);
    uint p01 = (b1 << 8u) | b0;
    uint p24 = (b2 << 16u) | p01;
    float ox = mad(asfloat(0x3a000801u), (float)(p01 & 0xfffu), -1.0f);
    float oy = mad(asfloat(0x3a000801u), (float)((p24 >> 12u) & 0xfffu), -1.0f);
    float oz = (1.0f - abs(ox)) - abs(oy);
    float t  = saturate(-oz);
    float nx = ox + ((ox >= 0.0f) ? -t : t);
    float ny = oy + ((oy >= 0.0f) ? -t : t);
    float inv_l = rsqrt(mad(oz, oz, mad(nx, nx, ny * ny)));
    return float3(mul_zs(nx, inv_l), mul_zs(ny, inv_l), mul_zs(oz, inv_l));
}

static float3 encode_oct12(float3 n) {
    float l1    = (abs(n.y) + abs(n.x)) + abs(n.z);
    float inv   = rcp(l1);
    float px_o  = mul_zs(n.x, inv);
    float py_o  = mul_zs(n.y, inv);
    float neg_z = saturate(mul_zs(n.z, -inv));
    float ox    = mad(n.x, inv, (px_o >= 0.0f) ? neg_z : -neg_z);
    float oy    = mad(n.y, inv, (py_o >= 0.0f) ? neg_z : -neg_z);
    uint  ux    = (uint)mad(asfloat(0x44fff000u), ox, asfloat(0x44fff000u));
    uint  uy    = (uint)mad(asfloat(0x44fff000u), oy, asfloat(0x44fff000u));
    uint  pack  = (uy << 12u) | ux;
    return float3(
        asfloat(0x3b808081u) * (float)(ux & 0xffu),
        asfloat(0x3b808081u) * (float)((pack >> 8u) & 0xffu),
        asfloat(0x3b808081u) * (float)((pack >> 16u) & 0xffu)
    );
}

static float3 decode_oct8(float u, float v) {
    float ox = mad(u, 2.0f, -1.0f);
    float oy = mad(v, 2.0f, -1.0f);
    float oz = (1.0f - abs(ox)) - abs(oy);
    float t  = saturate(-oz);
    float nx = ox + ((ox >= 0.0f) ? -t : t);
    float ny = oy + ((oy >= 0.0f) ? -t : t);
    float inv_l = rsqrt(mad(oz, oz, mad(nx, nx, ny * ny)));
    return float3(mul_zs(nx, inv_l), mul_zs(ny, inv_l), mul_zs(oz, inv_l));
}

static float3 decode_hemi_oct(float u, float v) {
    float du = mad(u, 2.0f, -1.0f);
    float dv = mad(v, 2.0f, -1.0f);
    float lx = 0.5f * (du + dv);
    float ly = 0.5f * (du - dv);
    float lz = (1.0f - abs(lx)) - abs(ly);
    float inv_l = rsqrt(mad(lz, lz, mad(lx, lx, ly * ly)));
    return float3(mul_zs(lx, inv_l), mul_zs(ly, inv_l), mul_zs(lz, inv_l));
}

static void duff_onb(float3 n, out float3 b1, out float3 b2) {
    float s   = (n.z >= 0.0f) ? 1.0f : -1.0f;
    float inv = rcp(s + n.z);
    float sx  = s * n.x;
    float iy  = mul_zs(inv, n.y);
    float bxy = mul_zs(iy, n.x);
    b1 = float3(mad(mul_zs(sx, n.x), inv, -1.0f), mul_zs(s, bxy), sx);
    b2 = float3(bxy, mad(iy, n.y, -s), n.y);
}

static float3 rotate_onb(float3 b1, float3 b2, float c, float sn) {
    return float3(
        mad(b2.x, sn, mul_zs(b1.x, c)),
        mad(b2.y, sn, mul_zs(b1.y, c)),
        mad(b2.z, sn, mul_zs(b1.z, c))
    );
}

static float3 transform_onb(float3 b1, float3 b2, float3 n, float3 loc) {
    return float3(
        mad(b1.x, loc.x, mad(b2.x, loc.y, mul_zs(n.x, loc.z))),
        mad(b1.y, loc.x, mad(b2.y, loc.y, mul_zs(n.y, loc.z))),
        mad(b1.z, loc.x, mad(b2.z, loc.y, mul_zs(n.z, loc.z)))
    );
}

static float srgb5_to_linear(uint c5) {
    float cf = (float)c5;
    float cn = asfloat(0x3d042108u) * cf;
    if (asfloat(0x3d25aee6u) < cn) {
        return exp2(asfloat(0x4019999au) * log2(mad(cf, asfloat(0x3cfa7b49u), asfloat(0x3d55891au))));
    }
    return asfloat(0x3b23a095u) * cf;
}

static float3 water_darken_fixed(float3 c) {
    float3 s   = sqrt(c);
    float3 den = mad(asfloat(0xbea8f5c4u), s, asfloat(0x40151eb8u));
    float3 num = mad(asfloat(0x40151eb8u), s, asfloat(0xbea8f5c4u));
    float3 r   = saturate(float3(mul_zs(num.x, rcp(den.x)), mul_zs(num.y, rcp(den.y)), mul_zs(num.z, rcp(den.z))));
    return r * r;
}

static float eval_ign(float x, float y, float fn) {
    float fx = mad(asfloat(0x40b2d2d8u), fn, x);
    float fy = mad(asfloat(0x40b2d2d8u), fn, y);
    float h  = frac_lt1(mad(asfloat(0x3d897143u), fx, asfloat(0x3bbf4590u) * fy));
    return frac_lt1(asfloat(0x4253ee82u) * h);
}

static bool eval_rt_stochastic(
    ByteAddressBuffer b_1580, uint sh_1580,
    uint frame_c180, bool is_indoor, float indoor_f,
    bool is_sub2, uint lobe,
    float fpx_c, float fpy_c,
    float3 V, float3 N_refl, float r_thresh)
{
    float4 c2e0      = asfloat(b_1580.Load4(cbv_addr(sh_1580, 0x02e0u)));
    float  r_scale   = saturate(mad(select(is_sub2, c2e0.z, c2e0.x), r_thresh, select(is_sub2, c2e0.w, c2e0.y)));
    float4 rt_params = asfloat(b_1580.Load4(cbv_addr(sh_1580, select(lobe == 3u, 0x00c0u, 0x0130u))));
    float4 c100      = asfloat(b_1580.Load4(cbv_addr(sh_1580, 0x0100u)));
    float  fn2       = (float)((frame_c180 & 7u) + 4u);
    float  ndv_r     = mad(V.z, N_refl.z, mad(V.x, N_refl.x, mul_zs(V.y, N_refl.y))) + r_thresh;
    float  pslope    = mad(rt_params.x - rt_params.z, indoor_f, rt_params.z);
    float  pbias     = mad(rt_params.y - rt_params.w, indoor_f, rt_params.w);
    float  prob_a    = mul_zs(saturate(mad(ndv_r, pslope, pbias)), r_scale);
    float  prob_b    = saturate(mad(select(is_indoor, c100.x, c100.z), r_thresh, select(is_indoor, c100.y, c100.w)));
    float  ign2      = eval_ign(fpx_c, fpy_c, fn2);
    return max(prob_b, prob_a) > ign2;
}

// -----------------------------------------------------------------------------
// Main Compute Kernel
// -----------------------------------------------------------------------------

[WaveSize(32)]
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint group_idx : SV_GroupIndex)
{
    const uint t0  = ud[1].x;
    const uint t1  = ud[1].y;
    const uint rc0 = ud[1].z;

    const uint lane = WaveGetLaneIndex();
    const uint tid  = (group_idx & ~31u) | lane;

    // 8x8 tile 2D Morton decode (each 2x2 quad maps to 4 consecutive lanes 4k..4k+3)
    const uint local_x = (tid & 1u) | ((tid >> 1u) & 2u) | ((tid >> 2u) & 4u);
    const uint local_y = ((tid >> 1u) & 1u) | ((tid >> 2u) & 2u) | ((tid >> 3u) & 4u);
    const uint px = (gid.x << 3u) + local_x;
    const uint py = (gid.y << 3u) + local_y;

    uint sh_t1_000, sh_t0_1620;
    ByteAddressBuffer b_t1_000  = open_raw(t1, 0x0000u, sh_t1_000);
    ByteAddressBuffer b_t0_1620 = open_cbv(t0, 0x1620u, sh_t0_1620);

    const float depth0 = open_tex2d_f(t0, 0x0dc0u).Load(int3((int)px, (int)py, 0)).x;
    uint tile_flag = 0u;
    if (b_t0_1620.Load(cbv_addr(sh_t0_1620, 0x09d8u)) != 0u) {
        uint t680 = open_tex2d_u(t0, 0x0680u).Load(int3((int)(px >> 4u), (int)(py >> 4u), 0)).x;
        tile_flag = (t680 != 0u) ? 1u : 0u;
    }

    const bool skip = (depth0 == 0.0f) || (tile_flag != 0u);
    if (skip) {
        float2 sdims = asfloat(b_t1_000.Load2(raw_addr(sh_t1_000, 0x0044u)));
        uint cx = (uint)min((float)px, sdims.x - 1.0f);
        uint cy = (uint)min((float)py, sdims.y - 1.0f);
        open_uav2d_f(t1, 0x0040u)[uint2(px, py)] = float4(1.0f, 1.0f, 1.0f, 1.0f);
        open_uav2d_f(t1, 0x00e0u)[uint2(cx, cy)] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        open_uav2d_f(t1, 0x0080u)[uint2(cx, cy)] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        open_uav2d_f(t1, 0x00c0u)[uint2(px, py)] = float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    // Per-Wave32 early exit (replaces 64-lane LDS ballot + 2 barriers)
    if (!WaveActiveAnyTrue(!skip)) {
        return;
    }

    // Load g_920 and g_6c0 early for active pixels so we can perform the intra-Wave32
    // 2x2 quad reduction (t1+0x20) BEFORE early-returning skipped lanes.
    // Note: bits 7 and 10 of mat_flags are never modified by any material branch.
    const uint quad_shift = ((py & 1u) << 2u) | ((px & 1u) << 1u);
    float4 g_920     = float4(0.0f, 0.0f, 0.0f, 0.0f);
    uint   g_6c0     = 0u;
    uint   mat_id    = 0u;
    uint   mat_flags = 0u;
    uint   q_active  = 0u;
    uint   q_bits    = 0u;

    if (!skip) {
        g_920     = open_tex2d_f(t0, 0x0920u).Load(int3((int)px, (int)py, 0));
        g_6c0     = open_tex2d_u(t0, 0x06c0u).Load(int3((int)px, (int)py, 0)).y;
        mat_id    = ((uint)(255.0f * g_920.w)) & 31u;
        mat_flags = MAT_FLAGS[mat_id];

        uint two_bits = (((mat_flags >> 6u) & 2u) | ((mat_flags >> 10u) & 1u)) ^ 1u;
        q_bits   = two_bits << quad_shift;
        q_active = ((g_6c0 & 3u) == 1u) ? 1u : 0u;
    }

    // -------------------------------------------------------------------------
    // Section 6 (hoisted): Intra-Wave32 2x2 quad reduction & UAV t1+0x20 store
    // (Executed converged by all 32 lanes; top-left lane writes even if skipped)
    // -------------------------------------------------------------------------
    {
        uint qa_h = q_active | WaveReadLaneAt(q_active, lane ^ 1u);
        uint qa_q = qa_h     | WaveReadLaneAt(qa_h,     lane ^ 2u);
        uint qb_h = q_bits   | WaveReadLaneAt(q_bits,   lane ^ 1u);
        uint qb_q = qb_h     | WaveReadLaneAt(qb_h,     lane ^ 2u);
        if ((quad_shift == 0u) && (qa_q != 0u)) {
            open_uav2d_u(t1, 0x0020u)[uint2(px >> 1u, py >> 1u)] = uint4(qb_q, qb_q, qb_q, qb_q);
        }
    }

    if (skip) {
        return;
    }

    // -------------------------------------------------------------------------
    // Section 2: Wetness factor, underwater mask & UAV t1+0x40
    // -------------------------------------------------------------------------
    uint sh_t0_2c0, sh_t0_300, sh_t0_1580;
    ByteAddressBuffer b_t0_2c0  = open_raw(t0, 0x02c0u, sh_t0_2c0);
    ByteAddressBuffer b_t0_300  = open_raw(t0, 0x0300u, sh_t0_300);
    ByteAddressBuffer b_t0_1580 = open_cbv(t0, 0x1580u, sh_t0_1580);

    float4 g_da0   = open_tex2d_f(t0, 0x0da0u).Load(int3((int)px, (int)py, 0));
    uint   w_1f8   = b_t0_2c0.Load(raw_addr(sh_t0_2c0, 0x01f8u));
    float  wet_rcp = rcp_pos_inf(mad(asfloat(0x3f010101u), 1.0f, -f16tof32(w_1f8 >> 16u)));

    float wet_raw  = 1.0f - g_da0.w;
    float wet_init = saturate(mul_zs(wet_rcp, wet_raw));

    uint2 vis_dims = b_t0_300.Load2(raw_addr(sh_t0_300, 0x0384u));
    float f_648    = asfloat(b_t0_300.Load(raw_addr(sh_t0_300, 0x0648u)));
    uint  vis_x    = min(vis_dims.x - 1u, px);
    uint  vis_y    = min(vis_dims.y - 1u, py >> 4u);
    uint  vis_bit  = 1u << (py & 15u);

    uint vis_word      = open_tex2d_u(t0, 0x07a0u).Load(int3((int)vis_x, (int)vis_y, 0)).x;
    bool is_underwater = (vis_word & vis_bit) != 0u;

    bool rain_flag = true;
    if (!(asfloat(0x3f7fbe77u) > f_648)) {
        float f_64c = asfloat(b_t0_300.Load(raw_addr(sh_t0_300, 0x064cu)));
        rain_flag = (asfloat(0x3a83126fu) < f_64c);
    }

    uint sh_t0_1640;
    ByteAddressBuffer b_t0_1640 = open_cbv(t0, 0x1640u, sh_t0_1640);
    uint mat_out_id = mat_id;
    if ((b_t0_1640.Load(cbv_addr(sh_t0_1640, 0x003cu)) & 2u) != 0u) {
        uint add_off = select(is_underwater, 60u,
                       select(or(0.0f < wet_init, ((mat_flags >> 10u) & 1u) == 1u), 30u,
                       select(rain_flag, 90u, 0u)));
        mat_out_id = mat_id + add_off;
    }
    float out_40 = asfloat(0x37800080u) * (float)(mat_out_id & 0xffu);
    open_uav2d_f(t1, 0x0040u)[uint2(px, py)] = float4(out_40, out_40, out_40, out_40);

    // -------------------------------------------------------------------------
    // Section 3: Camera ray, G-buffer loads, oct12 normals & water depth
    // -------------------------------------------------------------------------
    float4 m0       = asfloat(b_t1_000.Load4(raw_addr(sh_t1_000, 0x0010u)));
    float4 m1       = asfloat(b_t1_000.Load4(raw_addr(sh_t1_000, 0x0020u)));
    float3 m2       = asfloat(b_t1_000.Load3(raw_addr(sh_t1_000, 0x0030u)));
    float2 inv_dims = asfloat(b_t1_000.Load2(raw_addr(sh_t1_000, 0x004cu)));
    float2 pzw      = m2.yz;

    uint4 c_1580_180 = b_t0_1580.Load4(cbv_addr(sh_t0_1580, 0x0180u));
    uint  frame_c180 = c_1580_180.x;

    float px_f  = (float)px;
    float py_f  = (float)py;
    float fpx_c = px_f + 0.5f;
    float fpy_c = py_f + 0.5f;
    float ndc_x = mad(fpx_c + fpx_c, inv_dims.x, -1.0f);
    float ndc_y = mad(-(fpy_c + fpy_c), inv_dims.y, 1.0f);
    float3 ray  = float3(
        mad(m0.x, ndc_x, mad(ndc_y, m0.y, m0.z)),
        mad(m0.w, ndc_x, mad(ndc_y, m1.x, m1.y)),
        mad(m1.z, ndc_x, mad(ndc_y, m1.w, m2.x))
    );

    float depth_w = depth0;
    if (c_1580_180.z != 0u) {
        depth_w = abs(open_tex2d_f(t0, 0x0f80u).Load(int3((int)px, (int)py, 0)).x);
    }

    float4 g_1240 = open_tex2d_f(t0, 0x1240u).Load(int3((int)px, (int)py, 0));
    float4 g_bc0  = open_tex2d_f(t0, 0x0bc0u).Load(int3((int)px, (int)py, 0));
    float4 g_fa0  = open_tex2d_f(t0, 0x0fa0u).Load(int3((int)px, (int)py, 0));
    float4 g_13c0 = open_tex2d_f(t0, 0x13c0u).Load(int3((int)px, (int)py, 0));

    float3 n_base = decode_oct12(g_1240.yzw);
    float3 n_wet  = decode_oct12(g_da0.xyz);

    float3 spec_sq = g_bc0.xyz * g_bc0.xyz;
    float3 f0      = spec_sq * mad(-g_bc0.xyz, g_bc0.xyz, 2.0f);

    uint  obj_id    = (((uint)(255.0f * g_fa0.w)) << 8u) | ((uint)(255.0f * g_fa0.z));
    bool  is_indoor = (((g_6c0 >> 3u) & 1u) == 1u);
    float indoor_f  = is_indoor ? 1.0f : 0.0f;

    float rough_raw = 1.0f - g_1240.x;
    float coat_mask = 1.0f - g_fa0.y;

    float water_d = 0.0f;
    if (is_underwater) {
        float pdiff = pzw.y - pzw.x;
        float pprod = mul_zs(pzw.y, pzw.x);
        float pos_z = mul_zs(mul_zs(pprod, rcp(mad(pdiff, depth_w, pzw.x))), ray.z);

        uint sh_t1_100;
        ByteAddressBuffer b_t1_100 = open_cbv(t1, 0x0100u, sh_t1_100);
        float cam_z = asfloat(b_t1_100.Load(cbv_addr(sh_t1_100, 0x00c8u)));
        float w_ovr = asfloat(b_t0_1620.Load(cbv_addr(sh_t0_1620, 0x0930u)));
        float w_z   = (w_ovr < -1.0f || w_ovr > -1.0f)
                    ? w_ovr
                    : asfloat(b_t0_1620.Load(cbv_addr(sh_t0_1620, 0x074cu)));

        float wd0   = open_tex2d_f(t0, 0x1480u).Load(int3((int)px, (int)py, 0)).x;
        float wd1   = open_tex2d_f(t0, 0x0a60u).Load(int3((int)px, (int)py, 0)).x;
        float w_hit = asfloat(0xc47a0000u); // -1000.0f
        if (wd0 > 0.0f || wd1 > 0.0f) {
            if (wd1 > wd0) {
                w_hit = asfloat(b_t0_300.Load(raw_addr(sh_t0_300, 0x0370u)));
            } else {
                w_hit = mad(mul_zs(pprod, rcp(mad(pdiff, wd0, pzw.x))), ray.z, -cam_z);
            }
        }
        if (w_hit < asfloat(0xc47a0000u) || w_hit > asfloat(0xc47a0000u)) {
            w_z = w_hit;
        }
        water_d = max(max((cam_z - pos_z) + w_z, 0.0f), asfloat(0x38d1b717u));
    }

    // -------------------------------------------------------------------------
    // Section 4: Material-specific decoding tree
    // -------------------------------------------------------------------------
    float  coat_rough         = 0.0f;
    float  aniso              = 0.0f;
    float  coat_weight        = 0.0f;
    float  sheen_rough        = 0.0f;
    float  coat_f0            = asfloat(0x3d23d70au); // 0.04f
    float  wet_rough_override = 0.0f;
    float3 sheen_col          = float3(0.0f, 0.0f, 0.0f);
    uint   has_desat_cloth    = 0u;
    float  hair_scale         = 0.0f;
    uint   aniso_sign_bit     = 0u;
    float3 n_bent_a           = n_base;
    float3 n_hair_aux         = float3(0.0f, 0.0f, 1.0f);
    float3 n_primary          = n_base;
    float3 n_coat             = n_base;
    float3 T                  = float3(0.0f, 0.0f, 1.0f);

    if ((mat_flags & 0x80u) != 0u) {
        // Hair branch (0x22e8..0x2474)
        hair_scale = saturate(asfloat(0x41ac3006u) * f0.x);
        n_hair_aux = decode_oct8(g_13c0.z, g_13c0.w);

        uint  q      = (uint)(255.0f * g_13c0.y);
        float a      = asfloat(0x3f3504f3u) * g_13c0.x;
        float b      = sqrt(saturate(mad(-a, a, 1.0f)));
        bool  swp    = ((q >> 4u) & 1u) == 1u;
        bool  neg_c  = ((q >> 5u) & 1u) == 1u;
        bool  neg_sn = ((q >> 6u) & 1u) == 1u;
        float c      = swp ? b : a; c  = neg_c  ? -c  : c;
        float sn     = swp ? a : b; sn = neg_sn ? -sn : sn;
        float3 b1, b2;
        duff_onb(n_base, b1, b2);
        T = rotate_onb(b1, b2, c, sn);

        float hf0 = is_underwater ? asfloat(0x3bbf35bau) : asfloat(0x3d3e4dd8u);
        f0 = float3(hf0, hf0, hf0);
    } else if ((mat_flags & 0x2400u) == 0u) {
        // Standard material branches (0x0c90..0x1aa8)
        uint mat_flags_o = mat_flags;

        if ((mat_flags & 5u) == 5u) {
            // Case 1: anisotropic + clearcoat (mat_id 13)
            uint  q1   = (uint)mad(asfloat(0x407effffu), g_13c0.x, asfloat(0x3b808081u));
            bool  swp  = (q1 & 1u) == 1u;
            aniso_sign_bit = (q1 >> 1u) & 1u;
            float rem1 = saturate(asfloat(0x40818618u) * mad(asfloat(0xbe808081u), (float)q1, g_13c0.x));
            float a    = asfloat(0x3f3504f3u) * rem1;
            float b    = sqrt(mad(-a, a, 1.0f));
            float3 b1, b2;
            duff_onb(n_base, b1, b2);
            T      = rotate_onb(b1, b2, swp ? b : a, swp ? a : b);
            n_coat = transform_onb(b1, b2, n_base, decode_hemi_oct(g_13c0.z, g_13c0.w));

            uint q2     = (uint)mad(asfloat(0x3ffeffffu), g_bc0.w, asfloat(0x3b808081u));
            coat_weight = saturate(asfloat(0x40008102u) * mad(asfloat(0xbf008081u), (float)q2, g_bc0.w));
            coat_f0     = (q2 != 0u) ? asfloat(0x3da3d70au) : asfloat(0x3d23d70au);
            coat_rough  = g_13c0.y;
            aniso       = asfloat(0x3f4ccccdu);
        } else if ((mat_flags & 0x8001u) == 0x8001u) {
            // Case 2: tangent-frame / coat-normal (mat_id 14, 15)
            float3 b1, b2;
            duff_onb(n_base, b1, b2);
            uint q_y    = (uint)(255.0f * g_13c0.y);
            uint f0_sel = q_y;
            if ((mat_flags & 0x10000u) == 0u) {
                bool  swp    = (q_y & 1u) == 1u;
                bool  neg_sn = ((q_y >> 1u) & 1u) == 1u;
                bool  neg_c  = ((q_y >> 2u) & 1u) == 1u;
                float a      = asfloat(0x3f3504f3u) * g_13c0.z;
                float b      = sqrt(mad(-a, a, 1.0f));
                float c      = swp ? b : a; c  = neg_c  ? -c  : c;
                float sn     = swp ? a : b; sn = neg_sn ? -sn : sn;
                T = rotate_onb(b1, b2, c, sn);
                n_coat = n_base;

                uint q2     = (uint)mad(g_bc0.w, asfloat(0x3ffeffffu), asfloat(0x3b808081u));
                f0_sel      = q2;
                coat_weight = saturate(asfloat(0x40008102u) * mad(asfloat(0xbf008081u), (float)q2, g_bc0.w));
                coat_rough  = g_13c0.w;
            } else {
                uint q_w    = (uint)(255.0f * g_bc0.w);
                coat_weight = asfloat(0x3d888889u) * (float)(q_w & 15u);
                coat_rough  = asfloat(0x3d888889u) * (float)((q_w >> 4u) & 15u);
                n_coat      = transform_onb(b1, b2, n_base, decode_hemi_oct(g_13c0.z, g_13c0.w));
                T           = float3(0.0f, 0.0f, 0.0f);
            }
            coat_f0 = (f0_sel != 0u) ? asfloat(0x3da3d70au) : asfloat(0x3d23d70au);
        } else if ((mat_flags & 3u) == 3u) {
            // Case 3 (mat_id 16)
            float3 b1, b2;
            duff_onb(n_base, b1, b2);
            n_coat = transform_onb(b1, b2, n_base, decode_hemi_oct(g_13c0.z, g_13c0.w));
            uint q_w    = (uint)(255.0f * g_bc0.w);
            coat_weight = asfloat(0x3d888889u) * (float)(q_w & 15u);
            coat_rough  = asfloat(0x3d888889u) * (float)((q_w >> 4u) & 15u);
            uint q_y    = (uint)mad(g_13c0.y, asfloat(0x3ffeffffu), asfloat(0x3b808081u));
            coat_f0     = (q_y != 0u) ? asfloat(0x3da3d70au) : asfloat(0x3d23d70au);
        } else if ((mat_flags & 0x1001u) == 0x1001u) {
            // Case 4 (mat_id 17)
            float3 b1, b2;
            duff_onb(n_base, b1, b2);
            n_coat = transform_onb(b1, b2, n_base, decode_hemi_oct(g_13c0.z, g_13c0.w));
            uint q_w    = (uint)mad(g_bc0.w, asfloat(0x3ffeffffu), asfloat(0x3b808081u));
            coat_weight = saturate(asfloat(0x40008102u) * mad(asfloat(0xbf008081u), (float)q_w, g_bc0.w));
            coat_f0     = (q_w != 0u) ? asfloat(0x3da3d70au) : asfloat(0x3d23d70au);
            coat_rough  = g_13c0.y;
        } else if ((mat_flags & 12u) == 12u) {
            // Case 5: anisotropic cloth / velvet (mat_id 18, 19)
            uint  q_y   = (uint)mad(g_13c0.y, asfloat(0x3ffeffffu), asfloat(0x3b808081u));
            float rem_y = saturate(asfloat(0x40008102u) * mad(asfloat(0xbf008081u), (float)q_y, g_13c0.y));
            aniso       = mad(rem_y, 2.0f, -1.0f);
            bool  swp   = (q_y & 1u) == 1u;
            float a     = asfloat(0x3f3504f3u) * g_13c0.x;
            float b     = sqrt(mad(-a, a, 1.0f));
            float3 b1, b2;
            duff_onb(n_base, b1, b2);
            T = rotate_onb(b1, b2, swp ? b : a, swp ? a : b);

            uint p16 = (((uint)(255.0f * g_13c0.w)) << 8u) + (uint)(255.0f * g_13c0.z);
            sheen_col = float3(
                srgb5_to_linear(p16 & 31u),
                srgb5_to_linear((p16 >> 5u) & 31u),
                srgb5_to_linear((p16 >> 10u) & 31u)
            );
            has_desat_cloth = (p16 > 0x7fffu) ? 1u : 0u;
            if ((mat_flags & 32u) == 0u) {
                sheen_rough = asfloat(b_t0_2c0.Load(raw_addr(sh_t0_2c0, 0x013cu)));
            } else {
                f0 = float3(f0.x, f0.x, f0.x);
                sheen_rough = g_bc0.y;
            }
            if (g_bc0.w > 0.0f) {
                mat_flags_o = mat_flags | 16u;
            }
        } else if ((mat_flags & 10u) == 10u) {
            // Case 6: foliage / sheen-tinted (mat_id 20)
            sheen_col = sqrt(g_920.rgb) * g_13c0.w;
            if (g_bc0.w > 0.0f) {
                mat_flags_o = mat_flags | 16u;
            }
        } else if ((mat_flags & 0x8040u) == 0x8040u) {
            // Case 7 (mat_id 24)
            uint  q      = (uint)mad(g_bc0.w, asfloat(0x40feffffu), asfloat(0x3b808081u));
            bool  swp    = (q & 1u) == 1u;
            bool  neg_sn = ((q >> 1u) & 1u) == 1u;
            bool  neg_c  = ((q >> 2u) & 1u) == 1u;
            float rem    = saturate(asfloat(0x41039ce7u) * mad(asfloat(0xbe008081u), (float)q, g_bc0.w));
            float a      = asfloat(0x3f3504f3u) * rem;
            float b      = sqrt(mad(-a, a, 1.0f));
            float c      = swp ? b : a; c  = neg_c  ? -c  : c;
            float sn     = swp ? a : b; sn = neg_sn ? -sn : sn;
            float3 b1, b2;
            duff_onb(n_base, b1, b2);
            T = rotate_onb(b1, b2, c, sn);
        } else {
            // Case 8: default & bit-composed standard materials
            if ((mat_flags & 0x5210u) == 0u) {
                if ((mat_flags & 1u) == 0u) {
                    if ((mat_flags != 0u) && (g_bc0.w > 0.0f)) {
                        mat_flags_o = mat_flags | 16u;
                    }
                } else {
                    n_coat = decode_oct12(g_13c0.yzw);
                    uint q_w    = (uint)mad(g_bc0.w, asfloat(0x3ffeffffu), asfloat(0x3b808081u));
                    coat_weight = saturate(asfloat(0x40008102u) * mad(asfloat(0xbf008081u), (float)q_w, g_bc0.w));
                    coat_f0     = (q_w != 0u) ? asfloat(0x3da3d70au) : asfloat(0x3d23d70au);
                    coat_rough  = g_13c0.x;
                }
            }
            if (((mat_flags_o >> 2u) & 1u) == 1u) {
                uint  q_y   = (uint)mad(g_13c0.y, asfloat(0x3ffeffffu), asfloat(0x3b808081u));
                float rem_y = saturate(asfloat(0x40008102u) * mad(asfloat(0xbf008081u), (float)q_y, g_13c0.y));
                aniso       = mad(rem_y, 2.0f, -1.0f);
                bool  swp   = (q_y & 1u) == 1u;
                float a     = asfloat(0x3f3504f3u) * g_13c0.x;
                float b     = sqrt(mad(-a, a, 1.0f));
                float3 b1, b2;
                duff_onb(n_base, b1, b2);
                T = rotate_onb(b1, b2, swp ? b : a, swp ? a : b);
            }
            if ((mat_flags_o & 0x8200u) == 0x8000u) {
                T = float3(0.0f, 0.0f, 0.0f);
                if ((mat_flags_o & 0x10000u) == 0u) {
                    uint  q_y    = (uint)(255.0f * g_13c0.y);
                    bool  swp    = (q_y & 1u) == 1u;
                    bool  neg_sn = ((q_y >> 1u) & 1u) == 1u;
                    bool  neg_c  = ((q_y >> 2u) & 1u) == 1u;
                    float a      = asfloat(0x3f3504f3u) * g_13c0.z;
                    float b      = sqrt(mad(-a, a, 1.0f));
                    float c      = swp ? b : a; c  = neg_c  ? -c  : c;
                    float sn     = swp ? a : b; sn = neg_sn ? -sn : sn;
                    float3 b1, b2;
                    duff_onb(n_base, b1, b2);
                    T = rotate_onb(b1, b2, c, sn);
                }
            }
            if (((mat_flags_o >> 3u) & 1u) == 1u) {
                sheen_col   = g_13c0.xyz;
                sheen_rough = g_13c0.w;
            }
        }
        mat_flags = mat_flags_o;
    } else {
        // Special materials: eye/cornea (bit 10 = 0x400) and puddle/vehicle (bit 13 = 0x2000)
        uint sh_t0_15c0;
        ByteAddressBuffer b_t0_15c0 = open_cbv(t0, 0x15c0u, sh_t0_15c0);

        float screen_w = asfloat(b_t1_000.Load(raw_addr(sh_t1_000, 0x0044u)));
        uint  pix_lin  = (uint)mad(screen_w, py_f, px_f);
        uint  bit_word = asuint(open_tbuf_f(t0, 0x01a0u)[min(pix_lin >> 5u, MAX_ELEMENT)].x);
        uint  bit_flag = bit_word & (1u << (pix_lin & 31u));

        uint   mat_flags_o = mat_flags;
        uint   blend_flag  = 0u;
        float  blend_w     = 0.0f;
        float  iris_mask   = 0.0f;
        float  rough_out   = rough_raw;
        float  wet_out     = wet_raw;
        float3 n_wet_out   = n_wet;
        float3 n_prim_out  = n_base;
        float3 n_bent_out  = n_base;

        if ((mat_flags & 0x2000u) == 0u) {
            // Eye / cornea branch (bit 10 set, mat_id 21, 22)
            uint q_g  = (uint)(255.0f * g_13c0.y);
            uint q_r  = (uint)(255.0f * g_13c0.x);
            uint q_fa = (uint)(255.0f * g_fa0.x);

            coat_mask  = 1.0f - g_bc0.w;
            blend_flag = (q_fa >> 6u) & 1u;
            uint eye_idx = ((q_g << 8u) & 0x700u) | q_r;
            iris_mask  = ((q_g & 8u) == 0u) ? g_13c0.z : 0.0f;

            float3 U         = float3(1.0f, 0.0f, 0.0f);
            float3 W         = float3(0.0f, 1.0f, 0.0f);
            float3 vecB      = float3(0.0f, 0.0f, 1.0f);
            float3 n_eye_det = n_base;

            if (eye_idx != 0x7ffu) {
                uint sh_t0_3e0;
                ByteAddressBuffer b_t0_3e0 = open_raw(t0, 0x03e0u, sh_t0_3e0);
                float3 vecA = asfloat(b_t0_3e0.Load3(raw_addr(sh_t0_3e0, eye_idx * 32u)));
                vecB        = asfloat(b_t0_3e0.Load3(raw_addr(sh_t0_3e0, eye_idx * 32u + 12u)));

                float d_ab = mad(vecA.z, vecB.z, mad(vecA.x, vecB.x, mul_zs(vecA.y, vecB.y)));
                U = normalize_zs(vecA - d_ab * vecB);
                W = normalize_zs(float3(
                    mad(vecB.z, vecA.y, -mul_zs(vecB.y, vecA.z)),
                    mad(vecB.x, vecA.z, -mul_zs(vecB.z, vecA.x)),
                    mad(vecB.y, vecA.x, -mul_zs(vecB.x, vecA.y))
                ));

                if (g_13c0.z < 1.0f) {
                    float2 c38    = asfloat(b_t0_15c0.Load2(cbv_addr(sh_t0_15c0, 0x0038u)));
                    float2 uv_det = float2(c38.y * g_bc0.y, c38.y * g_bc0.z);
                    float2 s_det  = open_tex2d_f(t0, 0x05c0u).SampleLevel(s0, uv_det, 0.0f).xy;
                    float2 d_det  = c38.x * mad(s_det, 2.0f, -1.0f);
                    float3 dn     = d_det.x * U + d_det.y * W;
                    n_eye_det     = normalize_zs(mad(dn, 1.0f - g_13c0.z, n_base));
                }
            }

            n_coat     = n_eye_det;
            n_prim_out = n_eye_det;
            n_bent_out = n_base;
            n_wet_out  = normalize_zs(mad(n_wet - n_eye_det, wet_raw, n_eye_det));

            float2 c30  = asfloat(b_t0_15c0.Load2(cbv_addr(sh_t0_15c0, 0x0030u)));
            wet_out     = mad(c30.y - c30.x, wet_raw, c30.x);
            mat_flags_o = mat_flags | 1u;

            if ((iris_mask > asfloat(0x3ca0a0a1u)) && (eye_idx != 0x7ffu)) {
                mat_flags_o = mat_flags | 0x805u;
                float2 c40  = asfloat(b_t0_15c0.Load2(cbv_addr(sh_t0_15c0, 0x0040u)));
                float4 c50  = asfloat(b_t0_15c0.Load4(cbv_addr(sh_t0_15c0, 0x0050u)));
                rough_out   = c40.x;
                aniso       = c40.y;

                float2 p_ir  = mad(float2(g_bc0.y, g_bc0.z), 2.0f, -1.0f);
                float  r_len = sqrt(mad(p_ir.x, p_ir.x, p_ir.y * p_ir.y));
                float  r_pow = exp2(mul_zs(c50.z, log2(saturate(mul_zs(c50.x, r_len)))));
                float3 dir_i = normalize_zs(p_ir.x * U + p_ir.y * W);

                float3 diff_b = -dir_i - vecB;
                float3 step_b = c50.y * diff_b;
                float3 n_ir   = normalize_zs(mad(-r_pow, step_b, vecB + step_b));

                n_prim_out = normalize_zs(mad(n_ir - n_base, iris_mask, n_base));
                n_bent_out = n_prim_out;

                float neg_dot = mad(-dir_i.z, n_ir.z, mad(-dir_i.x, n_ir.x, -mul_zs(dir_i.y, n_ir.y)));
                T = normalize_zs(mad(-n_ir, neg_dot, -dir_i));
            }

            f0          = float3(f0.x, f0.x, f0.x);
            coat_rough  = rough_raw;
            blend_w     = wet_raw;
            coat_weight = 1.0f;
        } else {
            // Vehicle / puddle branch (bit 13 set, mat_id 29)
            mat_flags_o = mat_flags | 16u;
            float w_bit = (bit_flag != 0u) ? wet_raw : 0.0f;
            uint  q_r   = (uint)(255.0f * g_13c0.x);
            if (((q_r & 0x80u) | bit_flag) != 0u) {
                blend_flag = (((uint)(255.0f * g_fa0.x)) >> 6u) & 1u;
            }

            float mat_blend = 0.0f;
            if (((g_6c0 & 3u) == 1u) && (obj_id != 0xffffu)) {
                uint sh_540, sh_040, sh_1e0;
                ByteAddressBuffer b_540 = open_raw(t0, 0x0540u, sh_540);
                ByteAddressBuffer b_040 = open_raw(t0, 0x0040u, sh_040);
                ByteAddressBuffer b_1e0 = open_raw(t0, 0x01e0u, sh_1e0);
                uint ind0 = b_540.Load(raw_addr(sh_540, obj_id * 48u + 28u)) >> 16u;
                uint ind1 = b_040.Load(raw_addr(sh_040, ind0 * 416u + 356u));
                mat_blend = asfloat(b_1e0.Load(raw_addr(sh_1e0, ind1 * 60u + 52u)));
            }
            wet_rough_override = mad(mat_blend, g_13c0.y - rough_raw, rough_raw);
            coat_mask = 1.0f - g_bc0.w;

            if (bit_flag != 0u) {
                blend_w   = wet_raw;
                n_wet_out = normalize_zs(mad(w_bit, n_wet - n_base, n_base));
                wet_out   = asfloat(b_t0_15c0.Load(cbv_addr(sh_t0_15c0, 0x0034u))) * w_bit;
            }
        }

        uint bit10_mask = mat_flags_o & 0x400u;
        if ((bit10_mask | bit_flag) != 0u) {
            if (bit10_mask != 0u) {
                coat_mask = 1.0f - g_bc0.w;
            }
            if (blend_flag != 0u) {
                n_bent_out = normalize_zs(mad(blend_w, n_wet_out - n_bent_out, n_bent_out));
                n_prim_out = normalize_zs(mad(blend_w, n_wet_out - n_prim_out, n_prim_out));
            }
        }
        if (((mat_flags_o >> 11u) & 1u) == 1u) {
            float s48   = asfloat(b_t0_15c0.Load(cbv_addr(sh_t0_15c0, 0x0048u)));
            float lum   = mad(asfloat(0x3d93a92au), g_920.b,
                          mad(asfloat(0x3e59999au), g_920.r, asfloat(0x3f372474u) * g_920.g));
            float k_lum = saturate(asfloat(0x43a6aaabu) * (lum + asfloat(0xbb03126fu)));
            float k_ir  = s48 * iris_mask;
            f0 = mad(k_ir, g_920.rgb - f0.rrr, f0.rrr) * k_lum;
        }

        mat_flags = mat_flags_o;
        wet_raw   = wet_out;
        rough_raw = rough_out;
        n_wet     = n_wet_out;
        n_primary = n_prim_out;
        n_bent_a  = n_bent_out;
    }

    // -------------------------------------------------------------------------
    // Section 5: View vector, tangent/bitangent, roughness, IGN lobe & F0
    // -------------------------------------------------------------------------
    float  rough_bias = asfloat(b_t0_1580.Load(cbv_addr(sh_t0_1580, 0x01a0u)));
    uint   sub7       = g_6c0 & 7u;
    bool   is_hair    = ((mat_flags & 0x80u) != 0u);
    float3 n_aux      = select(or(!is_hair, sub7 == 5u), n_bent_a, n_hair_aux);

    float rough_cur  = saturate(rough_bias + rough_raw);
    float coat_r_cur = saturate(rough_bias + coat_rough);

    float  inv_ray = rsqrt(mad(ray.z, ray.z, mad(ray.x, ray.x, ray.y * ray.y)));
    float3 V       = mul_zs3(ray, -inv_ray);

    float3 B;
    if ((mat_flags & 0x8200u) == 0x8200u) {
        bool   use_z = (abs(n_primary.z) < asfloat(0x3f7d70a4u));
        float3 up    = use_z ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);
        T = normalize_zs(float3(
            -mul_zs(n_primary.y, up.z),
            mad(up.z, n_primary.x, -mul_zs(up.x, n_primary.z)),
            mul_zs(up.x, n_primary.y)
        ));
        B = float3(
            mad(T.z, n_primary.y, -mul_zs(T.y, n_primary.z)),
            mad(T.x, n_primary.z, -mul_zs(T.z, n_primary.x)),
            mad(T.y, n_primary.x, -mul_zs(T.x, n_primary.y))
        );
    } else {
        B = normalize_zs(float3(
            mad(T.y, n_primary.z, -mul_zs(T.z, n_primary.y)),
            mad(T.z, n_primary.x, -mul_zs(T.x, n_primary.z)),
            mad(T.x, n_primary.y, -mul_zs(T.y, n_primary.x))
        ));
    }

    float aniso_signed = select(aniso_sign_bit != 0u, -aniso, aniso);
    float aniso_val    = clamp(aniso_signed, asfloat(0xbf733333u), asfloat(0x3f733333u)) * coat_mask;

    float wet_sat       = saturate(mul_zs(wet_rcp, wet_raw));
    bool  has_bit10_cur = (((mat_flags >> 10u) & 1u) == 1u);
    float wet_w         = select(has_bit10_cur, wet_sat * coat_mask, wet_sat);

    float3 sheen_w = float3(1.0f, 1.0f, 1.0f);
    if (((mat_flags >> 3u) & 1u) == 1u) {
        sheen_w = sheen_col * coat_mask;
        if (water_d <= 0.0f) {
            sheen_w *= (1.0f - wet_w);
        }
    }

    bool  has_bit0    = ((mat_flags & 1u) == 1u);
    float coat_f0_eff = select(has_bit0, coat_f0, asfloat(0x3d23d70au));
    float coat_w_eff  = select(has_bit0, coat_weight * coat_mask, 0.0f);

    float3 n_hair_saved = float3(0.0f, 0.0f, 0.0f);
    if (is_hair) {
        f0 *= max(0.5f, hair_scale);
        n_hair_saved = n_hair_aux;
    }

    uint  mat_flags2 = select(and(coat_mask < 1.0f, has_bit10_cur), mat_flags & 0x0007f7ffu, mat_flags);
    float wet_r_ovr  = select(((mat_flags >> 13u) & 1u) == 1u, wet_rough_override, 0.0f);

    float rough_a     = 0.0f;
    float rough_cloth = 0.0f;
    if ((mat_flags2 & 0x4000u) == 0u) {
        if ((mat_flags2 & 8u) == 0u) {
            if ((mat_flags2 & 0x2480u) == 0u) {
                float4 c634 = asfloat(b_t0_300.Load4(raw_addr(sh_t0_300, 0x0634u)));
                rough_cur = saturate(c634.x + rough_cur);
                rough_cur = mad(c634.z, c634.y - rough_cur, rough_cur);
            }
        } else {
            rough_cloth = rough_cur;
            if (((mat_flags2 >> 1u) & 1u) == 1u) {
                sheen_rough = rough_cur;
                rough_cloth = asfloat(b_t0_2c0.Load(raw_addr(sh_t0_2c0, 0x0138u)));
            }
            if (water_d <= 0.0f) {
                uint  w_1c0 = b_t0_2c0.Load(raw_addr(sh_t0_2c0, 0x01c0u));
                float s_1ac = asfloat(b_t0_2c0.Load(raw_addr(sh_t0_2c0, 0x01acu)));
                float f_lo  = f16tof32(w_1c0);
                float inv_r = rcp_pos_inf(f16tof32(w_1c0 >> 16u) - f_lo);
                float tw    = saturate(mul_zs(inv_r, wet_w - f_lo));
                sheen_rough = 1.0f - min(asfloat(0x3f666666u), mad(s_1ac, tw, 1.0f - sheen_rough));
            }
            rough_cur = mad(sheen_rough - rough_cloth, coat_mask, rough_cloth);
        }
        rough_a = rough_cur;
    }

    float coat_r_final = 0.0f;
    if ((mat_flags2 & 1u) == 1u) {
        coat_r_final = coat_r_cur;
        rough_a = mad(max(rough_a, coat_r_cur) - rough_a, coat_w_eff, rough_a);
    }

    bool  has_bit10_m2 = (((mat_flags2 >> 10u) & 1u) == 1u);
    float wet_rough    = 0.0f;
    if (!has_bit10_m2 && !(0.0f >= wet_w)) {
        if ((mat_flags2 & 0x80u) != 0u) {
            wet_rough = mad(asfloat(0xbeccccccu), wet_w, 1.0f);
        } else if ((mat_flags2 & 0x2000u) == 0u) {
            wet_rough = mad(rough_a, -(wet_w * wet_w), rough_a);
        } else {
            uint sh_t0_15c0;
            ByteAddressBuffer b_t0_15c0 = open_cbv(t0, 0x15c0u, sh_t0_15c0);
            float2 c1c  = asfloat(b_t0_15c0.Load2(cbv_addr(sh_t0_15c0, 0x001cu)));
            float  ws   = c1c.y * wet_w;
            float  wsq  = saturate(ws * ws);
            wet_rough   = mad(c1c.x - rough_a, wsq, rough_a);
        }
    }

    // Uniform constant load (0x28e4..0x2900): no cross-lane broadcast needed
    uint  frame_idx = b_t0_300.Load(raw_addr(sh_t0_300, 0x05f0u));
    float ign       = eval_ign((float)(int)fpx_c, (float)(int)fpy_c, (float)((frame_idx + 18u) & 63u));

    bool wet_gt_zero = (0.0f < wet_w);
    bool is_sub2     = (sub7 == 2u);
    bool wet_hit     = and(wet_gt_zero, or(has_bit10_m2, ign < saturate(5.0f * wet_w)));
    uint lobe        = select(wet_hit, select(is_sub2, 0u, 3u), 0u);
    int  lobe_alt    = select(wet_hit, select(is_sub2, 3, 0), -1);

    bool coat_hit = and(and((mat_flags2 & 0x401u) == 1u, 0.0f < coat_w_eff), ign < saturate(coat_w_eff + coat_w_eff));
    if (coat_hit) {
        bool was_none = (lobe_alt == -1);
        lobe_alt = select(was_none, 0, 2);
        lobe     = select(was_none, 2u, lobe);
        bool ovr = and(is_sub2, wet_gt_zero);
        lobe_alt = select(ovr, 2, lobe_alt);
        lobe     = select(ovr, 3u, lobe);
    }
    bool sheen_any = or(or(sheen_w.x > 0.0f, sheen_w.y > 0.0f), sheen_w.z > 0.0f);
    bool sheen_hit = and(and(((mat_flags2 >> 3u) & 1u) == 1u, sheen_any), lobe_alt == -1);
    lobe = select(sheen_hit, 1u, lobe);

    // F0 tinting, clearcoat interface, wetness & underwater darkening
    if ((mat_flags2 & 12u) == 12u) {
        float3 s_tint = saturate((25.0f * sheen_w) * f0);
        if (has_desat_cloth != 0u) {
            float s140 = asfloat(b_t0_2c0.Load(raw_addr(sh_t0_2c0, 0x0140u)));
            float lum  = mad(asfloat(0x3d93a92au), s_tint.z,
                         mad(asfloat(0x3e59999au), s_tint.x, asfloat(0x3f372474u) * s_tint.y));
            s_tint = mad(s140, lum - s_tint, s_tint);
        }
        float blend_c = coat_mask;
        if ((mat_flags2 & 0x2420u) == 32u) {
            float m_sh = saturate(asfloat(0x42055556u) * max(max(sheen_w.x, sheen_w.y), sheen_w.z));
            blend_c = ((m_sh * m_sh) * coat_mask) * mad(-2.0f, m_sh, 3.0f);
        }
        f0 = mad(blend_c, s_tint - f0, f0);
    }

    if ((mat_flags2 & 1u) != 0u) {
        float  scf0   = sqrt(coat_f0_eff);
        float  inv_1m = rcp(1.0f - scf0);
        float  ip1    = mad(1.0f + scf0, inv_1m, 1.0f);
        float  im1    = mad(-(1.0f + scf0), inv_1m, 1.0f);
        float3 sf0    = sqrt(f0);
        float3 num    = mad(ip1, sf0, im1);
        float3 den    = mad(im1, sf0, ip1);
        float3 rc     = saturate(float3(mul_zs(num.x, rcp(den.x)), mul_zs(num.y, rcp(den.y)), mul_zs(num.z, rcp(den.z))));
        f0 = mad(rc * rc - f0, coat_w_eff, f0);
    }

    bool not_hair_m2 = ((mat_flags2 & 0x80u) == 0u);
    if (not_hair_m2 && wet_gt_zero) {
        float3 f0_w   = water_darken_fixed(f0);
        float  w_dark = select((mat_flags2 & 1u) == 0u, wet_w, wet_w * (1.0f - coat_w_eff));
        f0 = mad(f0_w - f0, w_dark, f0);
    }
    if ((water_d > 0.0f) && not_hair_m2) {
        float3 f0_w = water_darken_fixed(f0);
        f0 = select((mat_flags2 & 1u) != 0u, mad(f0_w - f0, 1.0f - coat_w_eff, f0), f0_w);
    }

    float rough_sel = select(((mat_flags2 >> 13u) & 1u) == 1u, wet_r_ovr, rough_a);

    // -------------------------------------------------------------------------
    // Section 7: Reflection lobe packing, RT eligibility & final UAV stores
    // -------------------------------------------------------------------------
    bool aniso_rt_cond = and(((mat_flags2 >> 2u) & 1u) == 1u, lobe == 0u);

    float3 n_refl     = select(lobe == 2u, n_coat, select(lobe == 3u, n_wet, n_primary));
    float  rough_refl = select(lobe == 1u, rough_cloth,
                        select(lobe == 2u, coat_r_final,
                        select(lobe == 3u, wet_rough, rough_sel)));

    float r_biased = saturate(rough_bias + rough_refl);
    float r_thresh = select(and(lobe == 3u, wet_raw < 0.5f),
                            saturate(asfloat(0x3f68ba2eu) * (r_biased + asfloat(0x3dcccccd))),
                            r_biased);

    uint hair_bit_m2  = mat_flags2 & 0x80u;
    bool rt_pass      = true;
    bool need_rt_eval = false;
    if (b_t0_1580.Load(cbv_addr(sh_t0_1580, 0x01fcu)) != 0u) {
        if ((mat_flags2 & 0x400u) != 0u) {
            rt_pass = false;
        } else if ((hair_bit_m2 == 0u) && (lobe != 1u)) {
            if (b_t0_1580.Load(cbv_addr(sh_t0_1580, 0x02b8u)) != 0u) {
                bool skip_stoch = or(sub7 == 3u, and(and(sub7 == 4u, ((mat_flags2 >> 4u) & 1u) == 1u), r_thresh > 0.0f));
                if (!skip_stoch) {
                    if (is_underwater) {
                        uint uw_word = open_tex2d_u(t0, 0x0fe0u).Load(int3((int)vis_x, (int)vis_y, 0)).x;
                        need_rt_eval = (uw_word & vis_bit) != 0u;
                    } else {
                        need_rt_eval = true;
                    }
                }
            } else {
                need_rt_eval = true;
            }
        }
    }

    // Single non-duplicated RT eligibility + planar-mirror check (replaces 3x/8x console copies)
    if (need_rt_eval) {
        bool forced_mirror = false;
        if (sub7 == 6u) {
            float  pdiff = pzw.y - pzw.x;
            float  pprod = mul_zs(pzw.y, pzw.x);
            float  lin_d = mul_zs(pprod, rcp(mad(pdiff, depth0, pzw.x)));
            float3 pos0  = mul_zs3(ray, lin_d);

            float3 p_n = asfloat(b_t0_300.Load3(raw_addr(sh_t0_300, 0x020cu)));
            float  p_d = asfloat(b_t0_300.Load(raw_addr(sh_t0_300, 0x021cu)));
            bool on_plane = (abs(mad(p_n.x, pos0.x, mad(p_n.y, pos0.y, mad(p_n.z, pos0.z, p_d)))) <= asfloat(0x3dcccccd));

            float4 pl0 = asfloat(b_t0_300.Load4(raw_addr(sh_t0_300, 0x02f4u)));
            bool inside = (mad(pl0.x, pos0.x, mad(pl0.y, pos0.y, mad(pl0.z, pos0.z, pl0.w))) > 0.0f);
            if (inside) {
                float4 pl1 = asfloat(b_t0_300.Load4(raw_addr(sh_t0_300, 0x0304u)));
                inside = (mad(pl1.x, pos0.x, mad(pl1.y, pos0.y, mad(pl1.z, pos0.z, pl1.w))) > 0.0f);
            }
            if (inside) {
                float4 pl2 = asfloat(b_t0_300.Load4(raw_addr(sh_t0_300, 0x0314u)));
                inside = (mad(pl2.x, pos0.x, mad(pl2.y, pos0.y, mad(pl2.z, pos0.z, pl2.w))) > 0.0f);
            }
            if (inside) {
                float4 pl3 = asfloat(b_t0_300.Load4(raw_addr(sh_t0_300, 0x0324u)));
                inside = (mad(pl3.x, pos0.x, mad(pl3.y, pos0.y, mad(pl3.z, pos0.z, pl3.w))) > 0.0f);
            }
            if (on_plane && inside) {
                float f_160 = asfloat(b_t0_300.Load(raw_addr(sh_t0_300, 0x0160u)));
                forced_mirror = !(f_160 < 1.0f || f_160 > 1.0f);
            }
        }
        if (!forced_mirror) {
            rt_pass = eval_rt_stochastic(
                b_t0_1580, sh_t0_1580, frame_c180, is_indoor, indoor_f, is_sub2, lobe,
                fpx_c, fpy_c, V, n_refl, r_thresh);
        }
    }

    // Anisotropic normal bending (0x3bd4..0x3c8c)
    if (aniso_rt_cond && rt_pass) {
        float3 D    = select(aniso_val < 0.0f, T, B);
        float  r2   = r_biased * r_biased;
        float  bend = saturate(5.0f * (r2 * r2)) * abs(aniso_val);
        float3 C    = float3(
            mad(D.y, V.z, -mul_zs(D.z, V.y)),
            mad(D.z, V.x, -mul_zs(D.x, V.z)),
            mad(D.x, V.y, -mul_zs(D.y, V.x))
        );
        float3 bent = float3(
            mad(C.y, D.z, -mul_zs(C.z, D.y)),
            mad(C.z, D.x, -mul_zs(C.x, D.z)),
            mad(C.x, D.y, -mul_zs(C.y, D.x))
        );
        n_refl = normalize_zs(mad(bend, bent - n_refl, n_refl));
    }

    // UAV t1+0x60: reflection normal (oct12) + biased roughness
    open_uav2d_f(t1, 0x0060u)[uint2(px, py)] = float4(encode_oct12(n_refl), r_biased);

    // UAV t1+0xa0: secondary/aux normal (oct12) + 7-bit roughness | hair flag
    float3 n_a0 = select(hair_bit_m2 == 0u, n_aux, n_hair_saved);
    if ((hair_bit_m2 != 0u) && (sub7 == 5u)) {
        n_a0 = normalize_zs(mad(asfloat(0x3f7d70a4u), n_primary, n_hair_saved));
    }
    uint  r7   = (uint)(127.0f * rough_sel);
    float a0_w = asfloat(0x3b808081u) * (float)(r7 | hair_bit_m2);
    open_uav2d_f(t1, 0x00a0u)[uint2(px, py)] = float4(encode_oct12(n_a0), a0_w);

    // UAV t1+0xc0: packed ray-classification / material mask dword
    bool has_multi_lobe = or(lobe_alt != -1, and((mat_flags2 & 8u) != 0u, sheen_any));
    uint mask_base = (lobe << 4u) | select(has_multi_lobe, 8u, 0u);
    uint mask_out;
    if (rt_pass) {
        mask_out = mask_base | 4u;
    } else {
        uint  mat_eff  = select(aniso_rt_cond, select(rc0 != 1u, mat_id, 30u), 0u);
        uint  low_bits = select(or(mat_eff == 30u, mat_eff == 2u), 2u, select(mat_eff == 13u, 3u, 1u));
        float f0_max   = max(max(f0.x, f0.y), f0.z);
        float f0_k     = saturate(asfloat(0x402cf915u) * (f0_max + asfloat(0xbda3d70au)));
        bool  mirror_b = and(and(f0_k == 1.0f, r_thresh < asfloat(0x3d4ccccdu)), (lobe - 1u) > 1u);
        mask_out = mask_base | low_bits | select(mirror_b, 0x80u, 0u);
    }
    float mask_f = asfloat(mask_out);
    open_uav2d_f(t1, 0x00c0u)[uint2(px, py)] = float4(mask_f, mask_f, mask_f, mask_f);
}
