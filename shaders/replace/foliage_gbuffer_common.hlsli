// Shared native HLSL implementation for the 6 identical PS_PropFoliageDeferredTo_GBuffer
// pixel shaders (eliminates wave64 live-quad emulation on Wave32 hosts):
//   - 6539386abadf88c7 (33e09f97): T1=(0x60, 0xe0, 0x180, 0x20), CB_DELTA=0x00
//   - 64ea0f3428db6a24 (490a951c): T1=(0x60, 0xc0, 0x140, 0x20), CB_DELTA=0x00
//   - 19e772d858b4a688 (490a951c): T1=(0x40, 0xa0, 0x100, 0x00), CB_DELTA=0x10
//   - 3dc92688d60c8ebd (33e09f97): T1=(0x40, 0xc0, 0x140, 0x00), CB_DELTA=0x10
//   - 5a503d418a1b63b6 (490a951c): T1=(0x60, 0xc0, 0x140, 0x20), CB_DELTA=0x10
//   - 47baf2fbbcf5889a (33e09f97): T1=(0x60, 0xe0, 0x180, 0x20), CB_DELTA=0x10
//
// Interface (matches the translated console pixel shaders):
//   - Root constants b0 space0 (ud2.x = table0, ud2.y = table1, ud2.z = table2, ud3.z = mat byte offset)
//   - Host descriptor table t252 space1 (slot table) and t253 (raw-view shifts) space1
//   - Bindless textures via ResourceDescriptorHeap, samplers [82, 75, 67] via SamplerDescriptorHeap
//   - Outputs: SV_Target0 (albedo.rgb, smoothness), SV_Target1 (oct_normal.xy, 1 - surf.r, unused),
//              SV_Target2 (motion_vector.xy)

#ifndef LARP_FOLIAGE_GBUFFER_COMMON_INCLUDED
#define LARP_FOLIAGE_GBUFFER_COMMON_INCLUDED

#ifndef FG_T1_DRAW_ID_OFF
#error "FG_T1_DRAW_ID_OFF must be defined before including foliage_gbuffer_common.hlsli"
#endif
#ifndef FG_T1_JITTER_OFF
#error "FG_T1_JITTER_OFF must be defined before including foliage_gbuffer_common.hlsli"
#endif
#ifndef FG_T1_CAM_OFF
#error "FG_T1_CAM_OFF must be defined before including foliage_gbuffer_common.hlsli"
#endif
#ifndef FG_T1_DITHER_OFF
#error "FG_T1_DITHER_OFF must be defined before including foliage_gbuffer_common.hlsli"
#endif
#ifndef FG_CB_MAT_DELTA
#error "FG_CB_MAT_DELTA must be defined before including foliage_gbuffer_common.hlsli"
#endif

cbuffer RootCB : register(b0, space0) {
    uint4 ud0;
    uint4 ud1;
    uint4 ud2; // .x = table0, .y = table1, .z = table2
    uint4 ud3; // .z = mat byte offset (Constants slot 4 dword 1)
};

ByteAddressBuffer t_views  : register(t252, space1);
ByteAddressBuffer t_shifts : register(t253, space1);

static const uint FG_MAX_BYTE = 2147483584u;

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
    return min(res, FG_MAX_BYTE);
}

static uint cbv_addr(uint shift, uint off) {
    return min(shift + off, FG_MAX_BYTE);
}

static float mul_zs(float a, float b) {
    return select(or(a == 0.0f, b == 0.0f), 0.0f, a * b);
}

static float fract_rdna(float x) {
    float f = frac(x);
    return select(f >= 1.0f, asfloat(0x3f7fffffu), f);
}

struct PSIn {
    noperspective   float4 sv_pos        : SV_Position;   // reg 0: xyzw (xy w used)
    linear          float4 tc0           : TEXCOORD0;     // reg 1: xyzw (xy used)
    linear          float3 tc1           : TEXCOORD1;     // reg 2: xyz (vertex normal)
    linear          float  col3          : COLOR3;        // reg 2: w   (visibility / AO fade)
    linear          float3 tc11          : TEXCOORD11;    // reg 3: xyz (view-space / grazing pos)
    linear          float3 tc2           : TEXCOORD2;     // reg 4: xyz (tangent)
    linear          float3 tc3           : TEXCOORD3;     // reg 5: xyz (bitangent)
    linear          float3 tc4           : TEXCOORD4;     // reg 6: xyz (camera-relative world pos)
    nointerpolation uint   tc5           : TEXCOORD5;     // reg 7: x   (unused, keeps layout)
    nointerpolation uint   is_front_face : SV_IsFrontFace;// reg 7: y
    linear          float4 col1          : COLOR1;        // reg 8: xyzw (tint color + weight)
    linear          float4 tc6           : TEXCOORD6;     // reg 9: xyzw (prev clip xy w)
};

struct PSOut {
    float4 rt0 : SV_Target0; // (albedo.rgb, 1 - roughness)
    float4 rt1 : SV_Target1; // (oct_n.xy, 1 - surf.r, unused)
    float2 rt2 : SV_Target2; // (motion_vector.xy)
};

PSOut main(PSIn pin) {
    const uint t0 = ud2.x;
    const uint t1 = ud2.y;
    const uint t2 = ud2.z;
    const uint mat_off = ud3.z;

    const float2 uv = pin.tc0.xy;

    // -------------------------------------------------------------------------
    // Phase 1: Albedo + alpha sample and grazing-angle alpha-clip discard
    // -------------------------------------------------------------------------
    uint sh_mat_heap;
    ByteAddressBuffer b_mat_heap = open_raw(t0, 0x0ac0u, sh_mat_heap);

    uint tex0_slot = b_mat_heap.Load(raw_addr(sh_mat_heap, mat_off & ~3u)) & 0x07ffffffu;
    Texture2D<float4> tex0 = ResourceDescriptorHeap[min(tex0_slot, TITLE_LIMIT)];
    SamplerState samp82 = SamplerDescriptorHeap[82];
    float4 albedo_sample = tex0.Sample(samp82, uv);

    uint sh_cb_mat;
    ByteAddressBuffer cb_mat = open_cbv(t2, 0x0000u, sh_cb_mat);

    // Load contiguous material clip/fade block: [0x98, 0x9c, 0xa0, 0xa4] + FG_CB_MAT_DELTA
    uint4 clip_block = cb_mat.Load4(cbv_addr(sh_cb_mat, 0x0098u + FG_CB_MAT_DELTA));
    uint  fade_enable = clip_block.x;
    float clip_base   = asfloat(clip_block.y);
    float clip_exp    = asfloat(clip_block.z);
    float clip_max    = asfloat(clip_block.w);

    const bool has_clip_exp  = or(clip_exp  < 0.0f, clip_exp  > 0.0f);
    const bool has_clip_base = or(clip_base < 0.0f, clip_base > 0.0f);
    if (or(has_clip_exp, has_clip_base)) {
        float thresh = clip_base;
        if (has_clip_exp) {
            // Geometric face normal from coarse screen-space derivatives of tc11.
            float3 dpdx = ddx_coarse(pin.tc11);
            float3 dpdy = ddy_coarse(pin.tc11);

            float3 c;
            c.x = mad(dpdx.y, dpdy.z, -mul_zs(dpdx.z, dpdy.y));
            c.y = mad(dpdx.z, dpdy.x, -mul_zs(dpdx.x, dpdy.z));
            c.z = mad(dpdx.x, dpdy.y, -mul_zs(dpdx.y, dpdy.x));

            float inv_c1 = rsqrt(mad(c.z, c.z, mad(c.x, c.x, c.y * c.y)));
            float3 c1 = float3(mul_zs(c.x, inv_c1), mul_zs(c.y, inv_c1), mul_zs(c.z, inv_c1));

            float inv_c2 = rsqrt(mad(c1.z, c1.z, mad(c1.x, c1.x, c1.y * c1.y)));
            float3 fn = float3(mul_zs(inv_c2, c1.x), mul_zs(inv_c2, c1.y), mul_zs(inv_c2, c1.z));

            float inv_p = rsqrt(mad(pin.tc11.z, pin.tc11.z, mad(pin.tc11.x, pin.tc11.x, pin.tc11.y * pin.tc11.y)));
            float3 pn = float3(mul_zs(pin.tc11.x, inv_p), mul_zs(pin.tc11.y, inv_p), mul_zs(pin.tc11.z, inv_p));

            float ndv = mad(-pn.z, fn.z, mad(-pn.x, fn.x, -mul_zs(pn.y, fn.y)));
            float graz = exp2(mul_zs(clip_exp, log2(abs(ndv))));
            thresh = clip_base + (1.0f - graz);
        }
        clip(saturate(albedo_sample.w) - min(clip_max, thresh));
    }

    // -------------------------------------------------------------------------
    // Phase 2: Instance clip-volume lookup and 3x3x3 voxel occupancy filter
    // -------------------------------------------------------------------------
    uint sh_draw_id, sh_inst_info, sh_clip_list, sh_clip_cfg;
    ByteAddressBuffer b_draw_id    = open_raw(t1, FG_T1_DRAW_ID_OFF, sh_draw_id);
    ByteAddressBuffer b_inst_info  = open_raw(t0, 0x0b20u, sh_inst_info);
    ByteAddressBuffer b_clip_list  = open_raw(t0, 0x0320u, sh_clip_list);
    ByteAddressBuffer b_clip_cfg   = open_raw(t0, 0x0120u, sh_clip_cfg);

    uint  draw_id         = b_draw_id.Load(raw_addr(sh_draw_id, 0x0014u));
    uint  inst_word       = b_inst_info.Load(raw_addr(sh_inst_info, (draw_id * 48u + 36u) & ~3u));
    uint  clip_off        = (inst_word & 0xffffu) * 76u;
    uint  inst_clip_flags = b_clip_list.Load(raw_addr(sh_clip_list, (clip_off + 72u) & ~3u));
    uint3 cfg_tail        = b_clip_cfg.Load3(raw_addr(sh_clip_cfg, 0x0020u));
    float max_dist        = max(asfloat(cfg_tail.x), 0.0f);
    uint  cfg_flags       = cfg_tail.z;

    float voxel_vis = 1.0f;
    if (and((cfg_flags & 1u) != 0u, (inst_clip_flags & 16u) == 0u)) {
        uint sh_cam;
        ByteAddressBuffer cb_camera = open_cbv(t1, FG_T1_CAM_OFF, sh_cam);
        float3 cam_pos = asfloat(cb_camera.Load3(cbv_addr(sh_cam, 0x00c0u)));
        float3 p_cam   = pin.tc4 - cam_pos;

        uint vol_count = b_clip_list.Load(raw_addr(sh_clip_list, clip_off & ~3u));
        uint max_vols  = min(vol_count, 128u);

        if (max_vols > 0u) {
            uint sh_clip_vols;
            ByteAddressBuffer b_clip_vols = open_raw(t0, 0x08e0u, sh_clip_vols);

            for (uint i = 0u; i < max_vols; ++i) {
                uint vol_idx  = b_clip_list.Load(raw_addr(sh_clip_list, (clip_off + (i << 2u) + 4u) & ~3u));
                uint vol_base = vol_idx * 84u;

                uint4 v0 = b_clip_vols.Load4(raw_addr(sh_clip_vols, vol_base & ~3u));
                uint4 v1 = b_clip_vols.Load4(raw_addr(sh_clip_vols, (vol_base + 16u) & ~3u));
                uint4 v2 = b_clip_vols.Load4(raw_addr(sh_clip_vols, (vol_base + 32u) & ~3u));
                uint4 v3 = b_clip_vols.Load4(raw_addr(sh_clip_vols, (vol_base + 48u) & ~3u));
                uint4 v4 = b_clip_vols.Load4(raw_addr(sh_clip_vols, (vol_base + 64u) & ~3u));

                uint   bit_off = v0.x;
                float3 r0      = asfloat(v0.yzw);
                float3 r1      = asfloat(v1.yzw);
                float3 r2      = asfloat(v2.yzw);
                float3 origin  = asfloat(uint3(v1.x, v2.x, v3.x));
                uint   pdims   = v3.y;
                float3 b_min   = asfloat(uint3(v3.z, v3.w, v4.x));
                float3 b_max   = asfloat(v4.yzw);

                uint   dim_x = pdims & 0x3ffu;
                uint   dim_y = (pdims >> 10u) & 0x3ffu;
                uint   dim_z = (pdims >> 20u) & 0x3ffu;
                float3 fdim  = float3(dim_x, dim_y, dim_z);

                float3 cell_sz;
                cell_sz.x = mul_zs(b_max.x - b_min.x, 1.0f / fdim.x);
                cell_sz.y = mul_zs(b_max.y - b_min.y, 1.0f / fdim.y);
                cell_sz.z = mul_zs(b_max.z - b_min.z, 1.0f / fdim.z);

                float3 rel = p_cam - origin;
                float3 loc;
                loc.x = mad(r2.x, rel.z, mad(r1.x, rel.y, mul_zs(r0.x, rel.x)));
                loc.y = mad(r2.y, rel.z, mad(r1.y, rel.y, mul_zs(r0.y, rel.x)));
                loc.z = mad(r2.z, rel.z, mad(r1.z, rel.y, mul_zs(r0.z, rel.x)));

                float3 gc;
                gc.x = mul_zs(loc.x - b_min.x, 1.0f / cell_sz.x);
                gc.y = mul_zs(loc.y - b_min.y, 1.0f / cell_sz.y);
                gc.z = mul_zs(loc.z - b_min.z, 1.0f / cell_sz.z);

                float sdf;
                if (gc.x >= 0.0f && gc.y >= 0.0f && gc.z >= 0.0f &&
                    gc.x < fdim.x && gc.y < fdim.y && gc.z < fdim.z) {
                    float3 d_edge = min(fdim - gc, gc);
                    float dx_w = mul_zs(cell_sz.x, d_edge.x);
                    float dy_w = mul_zs(cell_sz.y, d_edge.y);
                    float dz_w = mul_zs(cell_sz.z, d_edge.z);
                    sdf = -min(min(dx_w, dy_w), dz_w);
                } else {
                    float3 cl   = clamp(gc, 0.0f, fdim);
                    float3 diff = gc - cl;
                    float dx_w = mul_zs(cell_sz.x, diff.x);
                    float dy_w = mul_zs(cell_sz.y, diff.y);
                    float dz_w = mul_zs(cell_sz.z, diff.z);
                    sdf = sqrt(mad(dz_w, dz_w, mad(dy_w, dy_w, dx_w * dx_w)));
                }

                if (and(bit_off != 0xffffffffu, sdf <= max_dist)) {
                    if (sdf <= 0.0f) {
                        int3   base_cell  = int3(floor(gc));
                        float  filter_exp = asfloat(b_clip_cfg.Load(raw_addr(sh_clip_cfg, 0x000cu)));
                        float3 frac_ctr   = 0.5f - gc;
                        float  sum_occ = 0.0f;
                        float  sum_wt  = 0.0f;

                        [loop]
                        for (int dx = -1; dx <= 1; ++dx) {
                            int   cx  = base_cell.x + dx;
                            float fx  = frac_ctr.x + (float)cx;
                            float fx2 = fx * fx;
                            bool  okx = (uint)cx < dim_x;

                            [loop]
                            for (int dy = -1; dy <= 1; ++dy) {
                                int   cy   = base_cell.y + dy;
                                float fy   = frac_ctr.y + (float)cy;
                                float fxy2 = mad(fy, fy, fx2);
                                bool  okxy = and(okx, (uint)cy < dim_y);

                                [loop]
                                for (int dz = -1; dz <= 1; ++dz) {
                                    int   cz   = base_cell.z + dz;
                                    float fz   = frac_ctr.z + (float)cz;
                                    float dist = sqrt(mad(fz, fz, fxy2));
                                    float w    = exp2(mul_zs(filter_exp,
                                                             log2(saturate(asfloat(0xbf2aaaabu) * (dist - 1.5f)))));

                                    if (and(okxy, (uint)cz < dim_z)) {
                                        uint lin      = (((uint)cz * dim_y) + (uint)cy) * dim_x + (uint)cx;
                                        uint byte_off = ((lin >> 3u) & 0x1ffffffcu) + bit_off;
                                        uint bits     = b_mat_heap.Load(raw_addr(sh_mat_heap, byte_off));
                                        sum_occ = select((bits & (1u << (lin & 31u))) != 0u, sum_occ + w, sum_occ);
                                    }
                                    sum_wt += w;
                                }
                            }
                        }

                        voxel_vis = mad(-sum_occ, 1.0f / sum_wt, 1.0f);
                    }
                    break;
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Phase 3: Normal map, specular AA, albedo tint, roughness, motion vectors
    // -------------------------------------------------------------------------
    uint2 tex12_slots = b_mat_heap.Load2(raw_addr(sh_mat_heap, (mat_off + 4u) & ~3u)) & 0x07ffffffu;

    Texture2D<float4> tex1 = ResourceDescriptorHeap[min(tex12_slots.x, TITLE_LIMIT)];
    Texture2D<float4> tex2 = ResourceDescriptorHeap[min(tex12_slots.y, TITLE_LIMIT)];
    SamplerState samp67 = SamplerDescriptorHeap[67];
    SamplerState samp75 = SamplerDescriptorHeap[75];

    float2 nrm_rg = tex2.Sample(samp75, uv).xy;
    float4 surf   = tex1.Sample(samp67, uv);

    float2 tint_params = asfloat(cb_mat.Load2(cbv_addr(sh_cb_mat, 0x0020u)));
    float3 mat_params  = asfloat(cb_mat.Load3(cbv_addr(sh_cb_mat, 0x0084u + FG_CB_MAT_DELTA)));
    float  normal_strength     = mat_params.x;
    float  rough_fresnel_scale = mat_params.y;
    float  alpha_scale         = mat_params.z;

    float  face_sign = select(pin.is_front_face != 0u, 1.0f, -1.0f);
    float3 face_nrm  = face_sign * pin.tc1;

    float nx  = mad(nrm_rg.x, 2.0f, -1.0f);
    float ny  = mad(nrm_rg.y, 2.0f, -1.0f);
    float nz2 = mad(-nx, nx, mad(-ny, ny, 1.0f));
    float nz  = sqrt(max(asfloat(0x38d1b717u), nz2));

    bool scale_nrm = or(normal_strength < 1.0f, normal_strength > 1.0f);
    nx = select(scale_nrm, mul_zs(normal_strength, nx), nx);
    ny = select(scale_nrm, mul_zs(normal_strength, ny), ny);

    float3 n_raw;
    n_raw.x = mad(nx, pin.tc2.x, mad(ny, pin.tc3.x, mul_zs(face_nrm.x, nz)));
    n_raw.y = mad(nx, pin.tc2.y, mad(ny, pin.tc3.y, mul_zs(face_nrm.y, nz)));
    n_raw.z = mad(nx, pin.tc2.z, mad(ny, pin.tc3.z, mul_zs(face_nrm.z, nz)));

    float inv_nlen = rsqrt(mad(n_raw.z, n_raw.z, mad(n_raw.x, n_raw.x, n_raw.y * n_raw.y)));
    float3 N = float3(mul_zs(n_raw.x, inv_nlen),
                      mul_zs(n_raw.y, inv_nlen),
                      mul_zs(n_raw.z, inv_nlen));

    // Specular anti-aliasing from screen-space normal derivatives.
    float3 dNdx = ddx_coarse(N);
    float3 dNdy = ddy_coarse(N);
    float  n_var = mad(dNdy.z, dNdy.z, mad(dNdy.x, dNdy.x, dNdy.y * dNdy.y))
                 + mad(dNdx.z, dNdx.z, mad(dNdx.x, dNdx.x, dNdx.y * dNdx.y));

    uint sh_jitter, sh_frame;
    ByteAddressBuffer b_motion_jitter = open_raw(t1, FG_T1_JITTER_OFF, sh_jitter);
    ByteAddressBuffer b_frame_consts  = open_raw(t0, 0x06e0u, sh_frame);

    float2 jitter       = asfloat(b_motion_jitter.Load2(raw_addr(sh_jitter, 0x0044u)));
    float  spec_aa_bias = asfloat(b_frame_consts.Load(raw_addr(sh_frame, 0x0620u)));

    float rough_aa = sqrt(min(asfloat(0x3e3851ecu),
                              mul_zs(asfloat(0x3e22f983u) * n_var, spec_aa_bias + 1.0f)));

    // Fresnel roughness boost: (1 - dot(N, -V))^10.
    float inv_vlen = rsqrt(mad(pin.tc4.z, pin.tc4.z, mad(pin.tc4.x, pin.tc4.x, pin.tc4.y * pin.tc4.y)));
    float3 V = float3(mul_zs(pin.tc4.x, inv_vlen),
                      mul_zs(pin.tc4.y, inv_vlen),
                      mul_zs(pin.tc4.z, inv_vlen));
    float ndotv     = mad(-N.z, V.z, mad(N.x, -V.x, -mul_zs(N.y, V.y)));
    float om_ndotv  = saturate(1.0f - ndotv);
    float om2       = om_ndotv * om_ndotv;
    float om4       = om2 * om2;
    float om10      = (om4 * om4) * om2;

    float rough0    = surf.y;
    float r_delta   = mad(rough_fresnel_scale + 1.0f, rough0, -rough0);
    float roughness = saturate(mad(om10, r_delta, rough0) + rough_aa);

    // Albedo luminance-preserving vertex tint.
    float luma = mad(asfloat(0x3d93a92au), albedo_sample.z,
                     mad(asfloat(0x3e59999au), albedo_sample.x,
                         asfloat(0x3f372474u) * albedo_sample.y));
    float luma_scaled = mul_zs(tint_params.y, luma);
    float tint_w      = mul_zs(tint_params.x, mul_zs(surf.w, pin.col1.w));
    float3 albedo;
    albedo.x = mad(mad(luma_scaled, pin.col1.x, -albedo_sample.x), tint_w, albedo_sample.x);
    albedo.y = mad(mad(luma_scaled, pin.col1.y, -albedo_sample.y), tint_w, albedo_sample.y);
    albedo.z = mad(mad(luma_scaled, pin.col1.z, -albedo_sample.z), tint_w, albedo_sample.z);

    // Screen-space motion vectors.
    float inv_prev_w = 1.0f / pin.tc6.w;
    float mv_x = mad(jitter.x, 0.5f, mad(pin.tc6.x, inv_prev_w, -pin.sv_pos.x));
    float mv_y = mad(jitter.y, 0.5f, mad(pin.tc6.y, inv_prev_w, -pin.sv_pos.y));

    int   dither_seed  = (int)(10.0f * uv.y);
    float alpha_scaled = mul_zs(alpha_scale, albedo_sample.w);
    float vis_col3     = mul_zs(voxel_vis, pin.col3);
    float rt1_z        = 1.0f - surf.x;

    // -------------------------------------------------------------------------
    // Phase 4: Distance-based fade scaling & IGN stochastic dither discard
    // -------------------------------------------------------------------------
    uint3 frame_tail = b_frame_consts.Load3(raw_addr(sh_frame, 0x05e8u));
    if (and((inst_clip_flags & 2u) == 0u, fade_enable != 0u)) {
        float2 fade_params = asfloat(frame_tail.xy);
        float  t  = saturate(mul_zs(fade_params.y, pin.sv_pos.w - fade_params.x));
        float  t3 = (t * t) * t;
        vis_col3    = mul_zs(t, vis_col3);
        dither_seed = (int)mul_zs(t3, (float)dither_seed);
        mv_x        = mul_zs(t3, mv_x);
        mv_y        = mul_zs(t3, mv_y);
    }

    uint sh_global_alpha, sh_dither_flag;
    ByteAddressBuffer b_global_alpha = open_raw(t0, 0x0640u, sh_global_alpha);
    ByteAddressBuffer b_dither_flag  = open_raw(t1, FG_T1_DITHER_OFF, sh_dither_flag);

    uint   frame_idx     = frame_tail.z;
    float4 ga_block      = asfloat(b_global_alpha.Load4(raw_addr(sh_global_alpha, 0x0260u)));
    float  fade_factor   = ga_block.x;
    float  global_a_mul  = ga_block.w;
    uint   dither_invert = b_dither_flag.Load(raw_addr(sh_dither_flag, 0x0020u));

    uint  ign_idx = (frame_idx + (((uint)dither_seed << 4u) | 9u)) & 63u;
    float f_idx   = (float)ign_idx;
    float px      = mad(asfloat(0x40b2d2d8u), f_idx, pin.sv_pos.x);
    float py      = mad(asfloat(0x40b2d2d8u), f_idx, pin.sv_pos.y);
    float ign0    = fract_rdna(mad(asfloat(0x3d897143u), px, asfloat(0x3bbf4590u) * py));
    float noise   = fract_rdna(asfloat(0x4253ee82u) * ign0);

    float inv_vis     = 1.0f - vis_col3;
    float vis_term    = select(dither_invert != 0u,
                               mul_zs(fade_factor, inv_vis),
                               mad(-fade_factor, inv_vis, 1.0f));
    float final_alpha = mul_zs(saturate(mul_zs(alpha_scaled, global_a_mul)), vis_term);

    clip(final_alpha - noise);

    // -------------------------------------------------------------------------
    // Phase 5: Octahedral normal packing & G-buffer MRT export
    // -------------------------------------------------------------------------
    float inv_l1 = 1.0f / ((abs(N.y) + abs(N.x)) + abs(N.z));
    float ox     = mul_zs(N.x, inv_l1);
    float oy     = mul_zs(N.y, inv_l1);
    float fold   = saturate(mul_zs(N.z, -inv_l1));

    float oct_x  = mad(mad(N.x, inv_l1, select(ox >= 0.0f, fold, -fold)), 0.5f, 0.5f);
    float oct_y  = mad(mad(N.y, inv_l1, select(oy >= 0.0f, fold, -fold)), 0.5f, 0.5f);

    PSOut pout;
    pout.rt0 = float4(albedo, 1.0f - roughness);
    pout.rt1 = float4(oct_x, oct_y, rt1_z, rt1_z);
    pout.rt2 = float2(mv_x, mv_y);
    return pout;
}

#endif
