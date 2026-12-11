// 2dc364df5d3278b8, compute: indirect_diffuse_lighting:CS_FinalGather_0_1_1_0_a1d0fa7d_Wrapped
// Native -O3 HLSL replacement (100% faithful to RDNA2 disassembly & translated DXIL IR).
//
// Algorithm overview (8x4 threadgroup, wave32):
//   1. Tile dispatch decode (with Other(260) group_base = ud1.z) & optional checkerboard pixel mapping,
//      screen bounds check, early sky (depth == 0) and 16x16 tile mask cull -> zero diffuse UAV store.
//   2. Depth reprojection (active depth texture A or |B|), world position, 12+12-bit octahedral GBuffer
//      normal + 7-bit roughness unpack, 128x128x8 blue-noise fetch, terrain height/canopy tint, and
//      tangent-plane-error-adaptive probe-grid jitter.
//   3. Unified 3-stage bilateral screen-space probe gather (2x2 bilinear neighborhood + X/Y fallback
//      neighbors) with 24-bit xorshift-LCG hash PRNG, 4-slot weighted reservoir for SH diffuse probes,
//      1-slot weighted reservoir for primary specular probe, and best-score fallback probe.
//   4. 5-tap cross-filtered bent normal + distance-scaled spherical-cap cone angle + zonal-harmonic
//      convolved L0/L1/L2 SH basis.
//   5. Unified 56-byte fp16 SH probe evaluation (4-slot sqrt-compressed blend or fallback probe),
//      interior ambient fill, optional distant macro radiance map (s1) with radial smoothstep mask,
//      canopy tint + post-exposure, and RGB9E5_SHAREDEXP or float4 diffuse UAV store.
//   6. Packed AO / bent-normal-dot / fallback-flag metadata store (Table 1 +0x160).
//   7. Unified octahedral probe radiance atlas lookup (Duff ONB + Clarberg equal-area octahedral
//      polynomial + 2-mip clamped trilinear sample, s0) for clearcoat (with tanh-squared AO fade ->
//      Table 1 +0x180) and primary specular (Table 1 +0x1a0).
//   8. Even-pixel half-resolution probe distance feedback pack (5-5-6 bits -> Table 1 +0x200).
//
// Bindings:
//   b0, space0     : UserData (8 dwords: ud1.x = table 0, ud1.y = table 1, ud1.z = Other(260) group_base)
//   t252, space1   : SLOT_TABLES (slot table) and t253 (raw-view shifts)
//   s0, s1, space0 : Static samplers (s0: terrain/probe atlas, s1: macro radiance map)

#include "view_heap_layout.hlsli"

cbuffer UserData : register(b0, space0)
{
    uint4 ud0;
    uint4 ud1;
};

ByteAddressBuffer table_lists : register(t252, space1);
ByteAddressBuffer view_shifts : register(t253, space1);
SamplerState samp0 : register(s0, space0);
SamplerState samp1 : register(s1, space0);

static const uint MAX_BYTE    = 2147483584u;
static const uint MAX_ELEMENT = 134217727u;

// ---- Descriptor table helpers (t252 slot table + t253 raw-view shifts, dual-heap safe) ----

uint  tbl_addr(uint base, uint off)  { return ((base + off) >> 5u) << 2u; }
uint  tbl0_entry(uint off)           { return table_lists.Load(tbl_addr(ud1.x, off)); }
uint  tbl1_entry(uint off)           { return table_lists.Load(tbl_addr(ud1.y, off)); }
uint  entry_slot(uint e)             { return min(e, NULL_SLOT); }
uint  tbl0_slot(uint off)            { return entry_slot(tbl0_entry(off)); }
uint  tbl1_slot(uint off)            { return entry_slot(tbl1_entry(off)); }

struct CbvInfo
{
    uint slot;
    uint base;
};

CbvInfo decode_cbv(uint e)
{
    CbvInfo c;
    bool placed = (e >> 31u) != 0u;
    c.slot = min(select(placed, HEAP_VIEW_SLOT, e), NULL_SLOT);
    c.base = select(placed, e << 4u, 0u);
    return c;
}

uint cbv_at(uint base, uint off)
{
    return min(base + off, MAX_BYTE);
}

struct RawInfo
{
    uint slot;
    uint shift;
};

RawInfo decode_raw(uint e)
{
    RawInfo r;
    bool placed = (e >> 31u) != 0u;
    r.slot  = min(select(placed, HEAP_VIEW_SLOT, e), NULL_SLOT);
    r.shift = select(placed, e << 4u, view_shifts.Load(min(e, 2097151u) << 2u));
    return r;
}

uint raw_at(uint shift, uint off)
{
    uint a = off + shift;
    return min(select(a < shift, off, a), MAX_BYTE);
}

// ---- Exact RDNA2 math helpers (branchless under -HV 2021) ----

// v_mul_legacy_f32: 0 * anything (including Inf/NaN) == +0.0f
float mul_zs(float a, float b)
{
    precise float r = a * b;
    return select(or(a == 0.0f, b == 0.0f), 0.0f, r);
}

// v_med3_i32
int med3_i(int a, int b, int c)
{
    return max(min(a, b), min(max(a, b), c));
}

// 12+12-bit octahedral normal unpack from RGB8 unorm texel
float3 decodeOct12(float3 rgb)
{
    uint r8 = uint(mul_zs(255.0f, rgb.x));
    uint g8 = uint(mul_zs(255.0f, rgb.y));
    uint b8 = uint(mul_zs(255.0f, rgb.z));
    uint packed24 = r8 | (g8 << 8u) | (b8 << 16u);
    float ox = mad(asfloat(0x3a000801u), float(packed24 & 4095u), -1.0f);
    float oy = mad(asfloat(0x3a000801u), float((packed24 >> 12u) & 4095u), -1.0f);
    float oz = (1.0f - abs(ox)) - abs(oy);
    float t  = saturate(-oz);
    float nx = ox + select(ox >= 0.0f, -t, t);
    float ny = oy + select(oy >= 0.0f, -t, t);
    float invLen = rsqrt(mad(oz, oz, mad(nx, nx, ny * ny)));
    return float3(mul_zs(nx, invLen), mul_zs(ny, invLen), mul_zs(oz, invLen));
}

// SH L0/L1/L2 basis weights convolved with bent-normal spherical cap
struct SHBasis
{
    float sh0;
    float sh1_x;
    float sh1_y;
    float sh1_z;
    float sh2_xy;
    float sh2_yz;
    float sh2_z2;
    float sh2_xz;
    float sh2_x2y2;
};

// Evaluate 56-byte fp16 SH probe record (7 x half4, Table 0 +0x420)
float3 evalProbeSH(ByteAddressBuffer shBuf, uint shShift, uint probeIdx, SHBasis b)
{
    uint baseOff = probeIdx * 56u;
    uint4 d0 = shBuf.Load4(raw_at(shShift, baseOff));
    uint4 d1 = shBuf.Load4(raw_at(shShift, baseOff + 16u));
    uint4 d2 = shBuf.Load4(raw_at(shShift, baseOff + 32u));
    uint2 d3 = shBuf.Load2(raw_at(shShift, baseOff + 48u));

    float r  = mad(f16tof32(d0.x),        b.sh0, 0.0f);
    float g  = mad(f16tof32(d0.x >> 16u), b.sh0, 0.0f);
    float bl = mad(f16tof32(d0.y),        b.sh0, 0.0f);

    r  = mad(f16tof32(d0.y >> 16u), b.sh1_x, r);
    r  = mad(f16tof32(d0.z),        b.sh1_y, r);
    g  = mad(f16tof32(d0.z >> 16u), b.sh1_y, g);
    bl = mad(f16tof32(d0.w),        b.sh1_y, bl);
    g  = mad(f16tof32(d0.w >> 16u), b.sh1_x, g);

    r  = mad(f16tof32(d1.x),        b.sh1_z, r);
    g  = mad(f16tof32(d1.x >> 16u), b.sh1_z, g);
    bl = mad(f16tof32(d1.y),        b.sh1_z, bl);
    bl = mad(f16tof32(d1.y >> 16u), b.sh1_x, bl);

    r  = mad(f16tof32(d1.z),        b.sh2_xz,   r);
    g  = mad(f16tof32(d1.z >> 16u), b.sh2_xz,   g);
    bl = mad(f16tof32(d1.w),        b.sh2_xz,   bl);
    r  = mad(f16tof32(d1.w >> 16u), b.sh2_x2y2, r);

    r  = mad(f16tof32(d2.x),        b.sh2_yz,   r);
    g  = mad(f16tof32(d2.x >> 16u), b.sh2_yz,   g);
    bl = mad(f16tof32(d2.y),        b.sh2_yz,   bl);
    g  = mad(f16tof32(d2.y >> 16u), b.sh2_x2y2, g);

    r  = mad(f16tof32(d2.z),        b.sh2_xy,   r);
    g  = mad(f16tof32(d2.z >> 16u), b.sh2_xy,   g);
    bl = mad(f16tof32(d2.w),        b.sh2_xy,   bl);
    bl = mad(f16tof32(d2.w >> 16u), b.sh2_x2y2, bl);

    r  = mad(f16tof32(d3.x),        b.sh2_z2, r);
    g  = mad(f16tof32(d3.x >> 16u), b.sh2_z2, g);
    bl = mad(f16tof32(d3.y),        b.sh2_z2, bl);

    return float3(r, g, bl);
}

// Pack linear RGB to R9G9B9E5_SHAREDEXP (exact console bit-packing)
uint packRGB9E5(float3 rgb)
{
    float3 c = min(max(rgb, 0.0f), 65408.0f);
    float maxC = max(max(max(asfloat(0x37800000u), c.x), c.y), c.z);
    uint expBits = (asuint(maxC) + 0x07804000u) & 0x7F800000u;
    float expF = asfloat(expBits);
    uint r9 = asuint(expF + c.x) & 511u;
    uint g9 = asuint(expF + c.y) << 9u;
    uint b9 = asuint(expF + c.z) << 18u;
    uint e5 = (expBits << 4u) + 0x10000000u;
    return e5 | b9 | g9 | r9;
}

[numthreads(8, 4, 1)]
void main(uint3 groupId : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    // -------------------------------------------------------------------------
    // 1. Tile & pixel coordinate decode + bounds check
    // -------------------------------------------------------------------------
    uint g = groupId.x + ud1.z; // Other(260) split-dispatch group_base

    // Vectorized Table 1 prologue loads:
    //   0x1e0..0x240: outU (0x1e0), uavHalf (0x200), cbCam (0x220), cb0 (0x240)
    //   0x000..0x020: probeDist (0x000), tileList (0x020)
    uint4 t1_hi = table_lists.Load4(tbl_addr(ud1.y, 0x1e0u));
    uint2 t1_lo = table_lists.Load2(tbl_addr(ud1.y, 0x000u));

    CbvInfo cb0Info = decode_cbv(t1_hi.w);
    ByteAddressBuffer cb0 = ResourceDescriptorHeap[cb0Info.slot];

    uint4 cb0_1f0 = cb0.Load4(cbv_at(cb0Info.base, 496u));
    int   maxProbeLayers = int(cb0_1f0.y);     // 0x1f4
    bool  isChecker      = (cb0_1f0.z != 0u);  // 0x1f8
    float bentPowMaxExt  = asfloat(cb0_1f0.w); // 0x1fc

    uint tileIdx = g >> select(isChecker, 2u, 3u);
    uint yMask   = select(isChecker, 2u, 6u);

    Buffer<float4> tileListBuf = ResourceDescriptorHeap[entry_slot(t1_lo.y)];
    uint tileWord = asuint(tileListBuf[min(tileIdx, MAX_ELEMENT)].x);

    uint localX = ((g << 3u) & 8u) + tid.x;
    uint localY = ((g & yMask) << 1u) + tid.y;
    uint px = (tileWord & 0xFFFFu) + localX;
    uint tileY = tileWord >> 16u;
    uint py = select(isChecker,
                     tileY + (localY << 1u) + ((tileWord + localX) & 1u),
                     tileY + localY);

    float4 screenDim = asfloat(cb0.Load4(cbv_at(cb0Info.base, 16u))); // 0x010
    float fpx = float(px);
    float fpy = float(py);
    if ((screenDim.x - 1.0f) < fpx || (screenDim.y - 1.0f) < fpy)
        return;

    // -------------------------------------------------------------------------
    // 2. Early sky (depth == 0) and 16x16 tile mask cull (unified zero store)
    // -------------------------------------------------------------------------
    uint depthASlot = tbl0_slot(0xac0u);
    Texture2D<float4> depthTexA = ResourceDescriptorHeap[depthASlot];
    float rawDepthCheck = depthTexA.Load(int3(px, py, 0)).x;

    uint4 cb0_020  = cb0.Load4(cbv_at(cb0Info.base, 32u));
    uint frameIdx  = cb0_020.z; // 0x028
    uint useRgb9e5 = cb0_020.w; // 0x02c

    bool skipPixel = (rawDepthCheck == 0.0f);
    float uvX = 0.0f;
    float uvY = 0.0f;
    uint cbF60Entry = 0u;
    if (!skipPixel)
    {
        uvX = saturate((fpx + 0.5f) * screenDim.z);
        uvY = saturate((fpy + 0.5f) * screenDim.w);

        cbF60Entry = tbl0_entry(0xf60u);
        CbvInfo cbF60Pre = decode_cbv(cbF60Entry);
        ByteAddressBuffer cbF60PreBuf = ResourceDescriptorHeap[cbF60Pre.slot];
        uint2 maskFlags = cbF60PreBuf.Load2(cbv_at(cbF60Pre.base, 2520u)); // 0x9d8
        if (and(maskFlags.x != 0u, maskFlags.y != 0u))
        {
            Texture2D<uint4> tileMaskTex = ResourceDescriptorHeap[tbl0_slot(0x700u)];
            skipPixel = (tileMaskTex.Load(int3(px >> 4u, py >> 4u, 0)).x != 0u);
        }
    }

    if (skipPixel)
    {
        if (useRgb9e5 != 0u)
        {
            RWTexture2D<uint4> outU = ResourceDescriptorHeap[entry_slot(t1_hi.x)];
            outU[uint2(px, py)] = uint4(0u, 0u, 0u, 0u);
        }
        else
        {
            RWTexture2D<float4> outF = ResourceDescriptorHeap[tbl1_slot(0x1c0u)];
            outF[uint2(px, py)] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        return;
    }

    // -------------------------------------------------------------------------
    // 3. Hoist remaining Table 0 & Table 1 descriptor entries before any UAV store
    // -------------------------------------------------------------------------
    uint3 t1_060 = table_lists.Load3(tbl_addr(ud1.y, 0x060u)); // .x=rawView(0x060), .z=gbufNorm(0x0a0)
    uint3 t1_100 = table_lists.Load3(tbl_addr(ud1.y, 0x100u)); // .x=matFlags2(0x100), .z=ccGbuf(0x140)
    uint4 t1_160 = table_lists.Load4(tbl_addr(ud1.y, 0x160u)); // .x=outMeta(0x160), .y=uavCC(0x180), .z=uavSpec(0x1a0), .w=outF(0x1c0)

    uint4 t0_380 = table_lists.Load4(tbl_addr(ud1.x, 0x380u)); // .x=raw380(0x380), .w=raw3e0(0x3e0)
    uint3 t0_420 = table_lists.Load3(tbl_addr(ud1.x, 0x420u)); // .x=raw420(0x420), .z=raw460(0x460)
    uint3 t0_5c0 = table_lists.Load3(tbl_addr(ud1.x, 0x5c0u)); // .x=probeAO(0x5c0), .z=blueNoise(0x600)

    uint t0_2e0 = tbl0_entry(0x2e0u);
    uint t0_680 = tbl0_entry(0x680u);
    uint t0_740 = tbl0_entry(0x740u);
    uint t0_c80 = tbl0_entry(0xc80u);
    uint t0_d60 = tbl0_entry(0xd60u);

    CbvInfo cbF60Info = decode_cbv(cbF60Entry);
    ByteAddressBuffer cbF60 = ResourceDescriptorHeap[cbF60Info.slot];

    // -------------------------------------------------------------------------
    // 4. View ray, depth reprojection, GBuffer unpack, canopy tint, jitter
    // -------------------------------------------------------------------------
    uint depthFlag = cb0.Load(cbv_at(cb0Info.base, 324u)) & 1u; // 0x144

    RawInfo rawViewInfo = decode_raw(t1_060.x);
    ByteAddressBuffer rawView = ResourceDescriptorHeap[rawViewInfo.slot];
    float4 rv0 = asfloat(rawView.Load4(raw_at(rawViewInfo.shift, 8u)));  // projA, projB, rx.x, ry.x
    float4 rv1 = asfloat(rawView.Load4(raw_at(rawViewInfo.shift, 24u))); // rz.x, rx.y, ry.y, rz.y
    float3 rv2 = asfloat(rawView.Load3(raw_at(rawViewInfo.shift, 40u))); // rx.z, ry.z, rz.z
    float4 rv3 = asfloat(rawView.Load4(raw_at(rawViewInfo.shift, 68u))); // depthW, depthH, invDepthW, invDepthH

    float depthCoordX_f = rv3.x * uvX;
    float depthCoordY_f = rv3.y * uvY;
    float twoInvW = rv3.z + rv3.z;
    float twoInvH = rv3.w + rv3.w;
    uint depthX = uint(depthCoordX_f);
    uint depthY = uint(depthCoordY_f);

    float ndcX = mad(twoInvW, float(depthX) + 0.5f, -1.0f);
    float ndcY = mad(-twoInvH, float(depthY) + 0.5f, 1.0f);
    float rayX = mad(rv0.z, ndcX, mad(rv0.w, ndcY, rv1.x));
    float rayY = mad(rv1.y, ndcX, mad(rv1.z, ndcY, rv1.w));
    float rayZ = mad(rv2.x, ndcX, mad(ndcY, rv2.y, rv2.z));

    uint activeDepthSlot = depthASlot;
    if (depthFlag != 0u)
        activeDepthSlot = tbl0_slot(0xbc0u);
    Texture2D<float4> activeDepthTex = ResourceDescriptorHeap[activeDepthSlot];

    float dSampleRaw  = activeDepthTex.Load(int3(depthX, depthY, 0)).x;
    float depthSample = select(depthFlag != 0u, asfloat(asuint(dSampleRaw) & 0x7FFFFFFFu), dSampleRaw);

    float projBPlus1 = rv0.y + 1.0f;
    float linDepth   = mul_zs(rv0.x, 1.0f / (projBPlus1 - depthSample));

    CbvInfo cbCamInfo = decode_cbv(t1_hi.z);
    ByteAddressBuffer cbCam = ResourceDescriptorHeap[cbCamInfo.slot];
    float3 negCamPos = asfloat(cbCam.Load3(cbv_at(cbCamInfo.base, 192u))); // 0x0c0

    float relX   = mul_zs(linDepth, rayX);
    float relY   = mul_zs(linDepth, rayY);
    float relZ   = mul_zs(linDepth, rayZ);
    float worldX = mad(linDepth, rayX, -negCamPos.x);
    float worldY = mad(linDepth, rayY, -negCamPos.y);
    float worldZ = mad(linDepth, rayZ, -negCamPos.z);

    // GBuffer normal + roughness + material interior flag
    Texture2D<float4> gbufNormTex = ResourceDescriptorHeap[entry_slot(t1_060.z)];
    float4 gbuf0 = gbufNormTex.Load(int3(px, py, 0));

    Texture2D<uint4> matFlagsTex = ResourceDescriptorHeap[entry_slot(t0_740)];
    uint matFlags   = matFlagsTex.Load(int3(depthX, depthY, 0)).y;
    bool isInterior = (((matFlags >> 3u) & 1u) == 1u);
    float interiorF = select(isInterior, 1.0f, 0.0f);

    float3 N = decodeOct12(gbuf0.xyz);
    uint rough7u = uint(mul_zs(255.0f, gbuf0.w)) & 127u;
    float r7f = mul_zs(asfloat(0x3c010204u), float(rough7u));
    float roughness = max(asfloat(0x3a83126fu), r7f * r7f);

    float invLenRay = rsqrt(mad(rayZ, rayZ, mad(rayX, rayX, rayY * rayY)));
    float3 viewDir  = float3(mul_zs(invLenRay, rayX), mul_zs(invLenRay, rayY), mul_zs(invLenRay, rayZ));

    // Spatiotemporal 128x128x8 blue noise
    Buffer<float4> blueNoiseBuf = ResourceDescriptorHeap[entry_slot(t0_5c0.z)];
    uint bnIdx  = (px & 127u) | ((py & 127u) << 7u) | ((frameIdx & 7u) << 14u);
    uint bnWord = asuint(blueNoiseBuf[bnIdx].x);
    float bn0   = (float(bnWord & 255u) + 0.5f) * 0.00390625f;
    float bn1   = (float((bnWord >> 8u) & 255u) + 0.5f) * 0.00390625f;
    uint bnSeed = asuint((float((bnWord >> 16u) & 255u) + 0.5f) * 0.00390625f);

    // Terrain heightfield & canopy attenuation tint
    RawInfo raw3e0Info = decode_raw(t0_380.w);
    ByteAddressBuffer raw3e0 = ResourceDescriptorHeap[raw3e0Info.slot];
    float  terrainMinZ = asfloat(raw3e0.Load(raw_at(raw3e0Info.shift, 1744u)));  // 0x6d0
    float3 terrainP    = asfloat(raw3e0.Load3(raw_at(raw3e0Info.shift, 1756u))); // 0x6dc: maxZ, scaleX, scaleY
    float2 terrainOff  = asfloat(raw3e0.Load2(raw_at(raw3e0Info.shift, 1772u))); // 0x6ec: offX, offY

    float2 terrainUV    = float2(mad(terrainP.y, worldX, terrainOff.x), mad(terrainP.z, worldY, terrainOff.y));
    float terrainZRange = terrainP.x - terrainMinZ;

    Texture2D<float4> terrainHeightTex = ResourceDescriptorHeap[entry_slot(t0_680)];
    Texture2D<float4> terrainCanopyTex = ResourceDescriptorHeap[entry_slot(t0_d60)];
    float hSample = terrainHeightTex.SampleLevel(samp0, terrainUV, 0.0f).x;
    float cSample = terrainCanopyTex.SampleLevel(samp0, terrainUV, 0.0f).x;

    RawInfo raw380Info = decode_raw(t0_380.x);
    ByteAddressBuffer raw380 = ResourceDescriptorHeap[raw380Info.slot];
    uint3 gridInfo = raw380.Load3(raw_at(raw380Info.shift, 1796u)); // 0x704: gridW, gridH, cellSize
    uint gridW     = gridInfo.x;
    uint gridH     = gridInfo.y;
    float cellSize = float(gridInfo.z);

    float4 canopyParams = asfloat(raw380.Load4(raw_at(raw380Info.shift, 1944u))); // 0x798
    float4 cBlk0        = asfloat(raw380.Load4(raw_at(raw380Info.shift, 1960u))); // 0x7a8: colorA.xyz, colorB.x
    float4 cBlk1        = asfloat(raw380.Load4(raw_at(raw380Info.shift, 1976u))); // 0x7b8: colorB.yz, _, heightOff
    float3 colorA    = cBlk0.xyz;
    float3 colorB    = float3(cBlk0.w, cBlk1.x, cBlk1.y);
    float  heightOff = cBlk1.w;

    float invThick = 1.0f / canopyParams.z;
    invThick = select(isinf(invThick), abs(invThick), invThick);

    float canopyDistFade = saturate(mad(linDepth, canopyParams.x, canopyParams.y));
    float canopyFade     = max(0.0f, (1.0f - interiorF) - canopyDistFade);
    float3 canopyColor   = mad(colorB - colorA, canopyFade, colorA);

    float hAboveTerrain = mad(-canopyParams.z, cSample,
                              mad(-terrainZRange, hSample, worldZ - terrainMinZ) - heightOff);
    float hFrac      = saturate(mul_zs(invThick, hAboveTerrain));
    float cWeight    = saturate(mul_zs(cSample, canopyParams.w));
    float3 canopyTint = mad(mad(1.0f - canopyColor, hFrac, canopyColor - 1.0f), cWeight, 1.0f);

    // Adaptive tangent-plane-aware probe grid jitter
    float jitterScale = asfloat(cb0.Load(cbv_at(cb0Info.base, 104u))); // 0x068
    float jx = jitterScale * (bn0 * 2.0f - 1.0f);
    float jy = jitterScale * (bn1 * 2.0f - 1.0f);
    uint jDepthX = uint(cellSize * jx + depthCoordX_f);
    uint jDepthY = uint(cellSize * jy + depthCoordY_f);

    float jNdcX = mad(twoInvW, float(jDepthX) + 0.5f, -1.0f);
    float jNdcY = mad(-twoInvH, float(jDepthY) + 0.5f, 1.0f);
    float jRayX = mad(rv0.z, jNdcX, mad(rv0.w, jNdcY, rv1.x));
    float jRayY = mad(rv1.y, jNdcX, mad(rv1.z, jNdcY, rv1.w));
    float jRayZ = mad(rv2.x, jNdcX, mad(jNdcY, rv2.y, rv2.z));

    float jdRaw        = activeDepthTex.Load(int3(jDepthX, jDepthY, 0)).x;
    float jDepthSample = select(depthFlag != 0u, asfloat(asuint(jdRaw) & 0x7FFFFFFFu), jdRaw);
    float jLinDepth    = mul_zs(rv0.x, 1.0f / (projBPlus1 - jDepthSample));

    float planeD     = mad(-relZ, N.z, -mad(relX, N.x, mul_zs(relY, N.y)));
    float jPlaneDist = mad(mul_zs(jLinDepth, jRayX), N.x,
                       mad(mul_zs(jLinDepth, jRayY), N.y,
                       mad(mul_zs(jLinDepth, jRayZ), N.z, planeD)));

    float invCellSize = 1.0f / cellSize;
    float invLinDepth = 1.0f / linDepth;
    float jPlaneErr   = mul_zs(abs(jPlaneDist), invLinDepth);
    float jWeight     = mad(exp2(mul_zs(-10000.0f, jPlaneErr * jPlaneErr)), 0.75f, 0.25f);
    float gridPosX    = mad(jWeight, jx, mul_zs(depthCoordX_f, invCellSize));
    float gridPosY    = mad(jWeight, jy, mul_zs(depthCoordY_f, invCellSize));

    // -------------------------------------------------------------------------
    // 5. Unified 3-stage bilateral screen-space probe gather + reservoir sampling
    // -------------------------------------------------------------------------
    RawInfo raw460Info = decode_raw(t0_420.z);
    ByteAddressBuffer raw460 = ResourceDescriptorHeap[raw460Info.slot];

    int   shIdx0 = -1, shIdx1 = -1, shIdx2 = -1, shIdx3 = -1;
    float shW0   = 0.0f, shW1 = 0.0f, shW2 = 0.0f, shW3 = 0.0f;
    int   fallbackIdx       = -1;
    int   reservoirIdx      = -1;
    float sumW              = 0.0f;
    float bestFallbackScore = 0.0f;

    if (maxProbeLayers > 0)
    {
        int maxCellX = int(gridW) - 1;
        int maxCellY = int(gridH) - 1;
        int baseX    = int(gridPosX - 0.5f);
        int baseY    = int(gridPosY - 0.5f);
        float fGridW = float(gridW);
        float fGridH = float(gridH);
        float invMaxDepth = 1.0f / max(asfloat(0x3727c5acu), linDepth);
        uint layerStride  = gridW * gridH;

        [loop]
        for (uint cell = 0u; cell < 6u; ++cell)
        {
            int cx, cy;
            if (cell < 4u)
            {
                cx = med3_i(baseX + int(cell >> 1u), 0, maxCellX);
                cy = med3_i(baseY + int(cell & 1u),  0, maxCellY);
            }
            else if (cell == 4u)
            {
                float fracX = (0.5f - gridPosX) + floor(gridPosX);
                int stepX = select(fracX < 0.0f, -1, 0) + select(fracX > 0.0f, 1, 0);
                cx = med3_i(int(gridPosX) + stepX, 0, maxCellX);
                cy = med3_i(int(gridPosY),         0, maxCellY);
            }
            else
            {
                float fracY = (0.5f - gridPosY) + floor(gridPosY);
                int stepY = select(fracY < 0.0f, -1, 0) + select(fracY > 0.0f, 1, 0);
                cx = med3_i(int(gridPosX),         0, maxCellX);
                cy = med3_i(int(gridPosY) + stepY, 0, maxCellY);
            }

            uint probeIdx = uint(cy * int(gridW) + cx);

            [loop]
            for (int layer = 0; layer < maxProbeLayers; ++layer)
            {
                uint3 pData = raw460.Load3(raw_at(raw460Info.shift, probeIdx * 12u));
                uint  packedPos  = pData.x;
                float pDepth     = asfloat(pData.y);
                uint  packedNorm = pData.z;

                if (pDepth < 0.0f)
                    break;

                uint pPixX = packedPos & 8191u;
                uint pPixY = (packedPos >> 13u) & 8191u;

                float pnX = mad(asfloat(0x3c008081u), float(packedNorm & 255u), -1.0f);
                float pnY = mad(asfloat(0x3c008081u), float((packedNorm >> 8u) & 255u), -1.0f);
                float pnZ = mad(asfloat(0x3c008081u), float((packedNorm >> 16u) & 255u), -1.0f);
                float pnInvLen = rsqrt(mad(pnZ, pnZ, mad(pnX, pnX, pnY * pnY)));
                float pNx = mul_zs(pnInvLen, pnX);
                float pNy = mul_zs(pnInvLen, pnY);
                float pNz = mul_zs(pnZ, pnInvLen);

                float pUvX  = mul_zs(rv3.z, float(pPixX) + 0.5f);
                float pUvY  = mul_zs(rv3.w, float(pPixY) + 0.5f);
                float pNdcX = mad(pUvX, 2.0f, -1.0f);
                float pNdcY = mad(pUvY, -2.0f, 1.0f);

                float pRayX = mad(rv0.z, pNdcX, mad(rv0.w, pNdcY, rv1.x));
                float pRayY = mad(rv1.y, pNdcX, mad(rv1.z, pNdcY, rv1.w));
                float pRayZ = mad(rv2.x, pNdcX, mad(pNdcY, rv2.y, rv2.z));

                float dx = abs(mad(fGridW, pUvX, -gridPosX));
                float dy = abs(mad(fGridH, pUvY, -gridPosY));
                float wSpatial = exp2(mul_zs(asfloat(0xc038aa3bu), mad(dx, dx, dy * dy)));

                float nDot = max(0.0f, mad(pNz, N.z, mad(pNx, N.x, mul_zs(pNy, N.y))));

                float pPlaneDist = mad(mul_zs(pRayX, pDepth), N.x,
                                   mad(mul_zs(pRayY, pDepth), N.y,
                                   mad(mul_zs(pRayZ, pDepth), N.z, planeD)));
                float pRelPlane = mul_zs(abs(pPlaneDist), invLinDepth);
                float wPlane    = exp2(mul_zs(-500000.0f, pRelPlane * pRelPlane));

                float depthDiff = abs(pDepth - linDepth);
                float wDepth    = saturate(mul_zs(asfloat(0x3faaaaabu), -mul_zs(depthDiff, invMaxDepth)) + 1.0f);

                float w = mul_zs(mul_zs(mul_zs(nDot * nDot, wSpatial), wPlane), wDepth);

                float fbScore = mul_zs(max(0.5f, nDot), 1.0f / (depthDiff + 1.0f));
                bool betterFb = (fbScore > bestFallbackScore);
                bestFallbackScore = max(fbScore, bestFallbackScore);
                fallbackIdx = select(betterFb, int(probeIdx), fallbackIdx);

                if (w > 0.0f)
                {
                    sumW += w;

                    uint h = probeIdx + bnSeed;
                    h = (h & 0xFFFFFFu) * 0x00C083C5u + 0x3C6EF35Fu;
                    h ^= (h >> 12u);
                    h = (h & 0xFFFFFFu) * 0x00C083C5u + 0x4CDF5A75u;
                    h ^= (h >> 12u);
                    h = (h & 0xFFFFFFu) * 0x00C083C5u + 0x61C88639u;
                    h = (h & 0xFFFFFFu) ^ (h >> 12u);
                    float u = mul_zs(asfloat(0x33800000u), float(h));

                    reservoirIdx = select(u < mul_zs(w, 1.0f / sumW), int(probeIdx), reservoirIdx);

                    // Branchless min-weight slot selection (exact tie-breaking: 0 < 1 < 2 < 3)
                    bool lt1 = (shW1 < shW0);
                    uint  minSlot  = select(lt1, 1u, 0u);
                    float minSlotW = select(lt1, shW1, shW0);
                    bool lt2 = (shW2 < minSlotW);
                    minSlot  = select(lt2, 2u, minSlot);
                    minSlotW = select(lt2, shW2, minSlotW);
                    bool lt3 = (shW3 < minSlotW);
                    minSlot  = select(lt3, 3u, minSlot);
                    minSlotW = select(lt3, shW3, minSlotW);

                    float key = exp2(mul_zs(log2(u), 1.0f / w));
                    bool rep  = (key > minSlotW);
                    bool rep0 = and(rep, minSlot == 0u);
                    bool rep1 = and(rep, minSlot == 1u);
                    bool rep2 = and(rep, minSlot == 2u);
                    bool rep3 = and(rep, minSlot == 3u);
                    shIdx0 = select(rep0, int(probeIdx), shIdx0);
                    shW0   = select(rep0, w,             shW0);
                    shIdx1 = select(rep1, int(probeIdx), shIdx1);
                    shW1   = select(rep1, w,             shW1);
                    shIdx2 = select(rep2, int(probeIdx), shIdx2);
                    shW2   = select(rep2, w,             shW2);
                    shIdx3 = select(rep3, int(probeIdx), shIdx3);
                    shW3   = select(rep3, w,             shW3);
                }

                if (int(packedPos) >= 0)
                    break;

                probeIdx += layerStride;
            }

            if (and(cell >= 3u, !(sumW == 0.0f)))
                break;
        }
    }

    bool noValidProbe = (sumW == 0.0f);
    int  bestProbeIdx = select(reservoirIdx != -1, reservoirIdx, fallbackIdx);

    // -------------------------------------------------------------------------
    // 6. 5-tap cross-filtered bent normal + spherical-cap cone angle
    // -------------------------------------------------------------------------
    Texture2D<float4> bentNormTex = ResourceDescriptorHeap[entry_slot(t0_c80)];
    float3 bR = mad(bentNormTex.Load(int3(px + 1u, py,      0)).xyz, 2.0f, -1.0f);
    float3 bL = mad(bentNormTex.Load(int3(px - 1u, py,      0)).xyz, 2.0f, -1.0f);
    float3 bD = mad(bentNormTex.Load(int3(px,      py + 1u, 0)).xyz, 2.0f, -1.0f);
    float3 bU = mad(bentNormTex.Load(int3(px,      py - 1u, 0)).xyz, 2.0f, -1.0f);
    float3 bC = mad(bentNormTex.Load(int3(px,      py,      0)).xyz, 2.0f, -1.0f);

    float sR = select(mad(N.z, bR.z, mad(N.x, bR.x, mul_zs(N.y, bR.y))) > 0.0f, 1.0f, 0.0f);
    float sL = select(mad(N.z, bL.z, mad(N.x, bL.x, mul_zs(N.y, bL.y))) > 0.0f, 1.0f, 0.0f);
    float sD = select(mad(N.z, bD.z, mad(N.x, bD.x, mul_zs(N.y, bD.y))) > 0.0f, 1.0f, 0.0f);
    float sU = select(mad(N.z, bU.z, mad(N.x, bU.x, mul_zs(N.y, bU.y))) > 0.0f, 1.0f, 0.0f);

    float k08 = asfloat(0x3f4ccccdu); // 0.8f
    float wR = k08 * sR;
    float wL = k08 * sL;
    float wD = k08 * sD;
    float wU = k08 * sU;
    float invWSum = 1.0f / mad(k08, sU, mad(k08, sD, mad(k08, sL, mad(k08, sR, 1.0f))));

    float3 bSum = mad(wU, bU, mad(wD, bD, mad(wL, bL, mad(wR, bR, bC))));
    float lenSum = mad(wU, sqrt(mad(bU.z, bU.z, mad(bU.x, bU.x, bU.y * bU.y))),
                   mad(wD, sqrt(mad(bD.z, bD.z, mad(bD.x, bD.x, bD.y * bD.y))),
                   mad(wL, sqrt(mad(bL.z, bL.z, mad(bL.x, bL.x, bL.y * bL.y))),
                   mad(wR, sqrt(mad(bR.z, bR.z, mad(bR.x, bR.x, bR.y * bR.y))),
                           sqrt(mad(bC.z, bC.z, mad(bC.x, bC.x, bC.y * bC.y)))))));

    float3 bAvg      = float3(mul_zs(bSum.x, invWSum), mul_zs(bSum.y, invWSum), mul_zs(bSum.z, invWSum));
    float lenAvg     = mul_zs(lenSum, invWSum);
    float invLenBAvg = rsqrt(mad(bAvg.z, bAvg.z, mad(bAvg.x, bAvg.x, bAvg.y * bAvg.y)));
    float3 bentVec = float3(
        mul_zs(mul_zs(lenAvg, bAvg.x), invLenBAvg),
        mul_zs(mul_zs(lenAvg, bAvg.y), invLenBAvg),
        mul_zs(mul_zs(lenAvg, bAvg.z), invLenBAvg)
    );
    float bentLen = sqrt(mad(bentVec.z, bentVec.z, mad(bentVec.x, bentVec.x, bentVec.y * bentVec.y)));

    float3 shDir   = N;
    float  bentAO  = bentLen;
    float  cosCone = -1.0f;

    float4 cb0_0e0 = asfloat(cb0.Load4(cbv_at(cb0Info.base, 224u))); // 0x0e0..0x0ec: bentPowMin, bentPowMaxInt, specAoMin, specAoMax

    if (bentLen < 1.0f)
    {
        float fovScale     = asfloat(cbCam.Load(cbv_at(cbCamInfo.base, 84u))); // 0x054
        float distFactor   = saturate(mul_zs(mul_zs(rv3.y, mul_zs(asfloat(0x3d4ccccdu), fovScale)), invLinDepth));
        float bentStrength = asfloat(cb0.Load(cbv_at(cb0Info.base, 220u)));    // 0x0dc
        float bentPowMin   = cb0_0e0.x;
        float bentPowMax   = select(isInterior, cb0_0e0.y, bentPowMaxExt);

        float bentPow = mad(bentPowMax - bentPowMin, distFactor, bentPowMin);
        bentAO = exp2(mul_zs(bentPow, log2(bentLen)));
        float blendW = mad(bentStrength, bentAO - 1.0f, 1.0f);
        if (blendW > 0.0f)
        {
            float invBentAO = 1.0f / bentAO;
            float3 bNorm = float3(
                mul_zs(bentVec.x, invBentAO),
                mul_zs(bentVec.y, invBentAO),
                mul_zs(bentVec.z, invBentAO)
            );
            float3 mixed = float3(
                mad(mad(invBentAO, -bentVec.x, N.x), blendW, bNorm.x),
                mad(mad(invBentAO, -bentVec.y, N.y), blendW, bNorm.y),
                mad(mad(invBentAO, -bentVec.z, N.z), blendW, bNorm.z)
            );
            float invLenM = rsqrt(mad(mixed.z, mixed.z, mad(mixed.x, mixed.x, mixed.y * mixed.y)));
            shDir = float3(mul_zs(invLenM, mixed.x), mul_zs(mixed.y, invLenM), mul_zs(mixed.z, invLenM));
        }
        cosCone = saturate(1.0f - blendW);
    }

    // -------------------------------------------------------------------------
    // 7. Zonal-harmonic spherical-cap SH basis + unified probe SH evaluation
    // -------------------------------------------------------------------------
    float c2         = cosCone * cosCone;
    float oneMinusC2 = mad(-cosCone, cosCone, 1.0f);
    float oneMinusC3 = mad(-c2, cosCone, 1.0f);
    float oneMinusC4 = mad(-c2, c2, 1.0f);
    float band2Scale = mad(3.0f, oneMinusC4, -(oneMinusC2 + oneMinusC2));
    float l1Factor   = mul_zs(asfloat(0x3efa2a1cu), oneMinusC3);

    SHBasis shBasis;
    shBasis.sh0      = mul_zs(asfloat(0x3f62dfc6u), oneMinusC2);
    shBasis.sh1_x    = mul_zs(mul_zs(asfloat(0x40060a92u), shDir.x), l1Factor);
    shBasis.sh1_y    = mul_zs(mul_zs(asfloat(0x40060a92u), shDir.y), l1Factor);
    shBasis.sh1_z    = mul_zs(mul_zs(asfloat(0x40060a92u), shDir.z), l1Factor);
    shBasis.sh2_xy   = mul_zs(mul_zs(mul_zs(asfloat(0x3f5bab7eu), shDir.x), shDir.y), band2Scale);
    shBasis.sh2_yz   = mul_zs(mul_zs(mul_zs(asfloat(0x3f5bab7eu), shDir.y), shDir.z), band2Scale);
    shBasis.sh2_z2   = mul_zs(mad(shDir.z * shDir.z, asfloat(0x3f3e3d5eu), asfloat(0xbe7da728u)), band2Scale);
    shBasis.sh2_xz   = mul_zs(mul_zs(mul_zs(asfloat(0x3f5bab7eu), shDir.x), shDir.z), band2Scale);
    shBasis.sh2_x2y2 = mul_zs(mul_zs(asfloat(0x3edbab7eu), mad(shDir.x, shDir.x, -(shDir.y * shDir.y))), band2Scale);

    RawInfo raw420Info = decode_raw(t0_420.x);
    ByteAddressBuffer raw420 = ResourceDescriptorHeap[raw420Info.slot];

    float3 shAccum = float3(0.0f, 0.0f, 0.0f);
    float  shWeightSum = 0.0f;
    bool   usedFallbackSH = false;

    [loop]
    for (uint s = 0u; s < 5u; ++s)
    {
        float sw;
        int   spIdx;
        if (s < 4u)
        {
            sw    = select(s == 0u, shW0,   select(s == 1u, shW1,   select(s == 2u, shW2,   shW3)));
            spIdx = select(s == 0u, shIdx0, select(s == 1u, shIdx1, select(s == 2u, shIdx2, shIdx3)));
            if (or(!(sw > 0.0f), spIdx == -1))
                continue;
        }
        else
        {
            if (shWeightSum > 0.0f)
                break;
            usedFallbackSH = true;
            sw    = 1.0f;
            spIdx = bestProbeIdx;
        }

        float3 sc = max(0.0f, evalProbeSH(raw420, raw420Info.shift, uint(spIdx), shBasis));
        if (s < 4u)
        {
            shWeightSum += sw;
            sc = select(sc > 1.0f, sqrt(sc), sc);
            shAccum = mad(sc, sw, shAccum);
        }
        else
        {
            shAccum = sc;
        }
    }

    RawInfo raw2e0Info = decode_raw(t0_2e0);
    ByteAddressBuffer raw2e0 = ResourceDescriptorHeap[raw2e0Info.slot];
    float2 expPair = asfloat(raw2e0.Load2(raw_at(raw2e0Info.shift, 0u))); // [0]=giScale, [4]=postScale

    float3 irr = shAccum;
    if (!usedFallbackSH)
    {
        float invShW = 1.0f / shWeightSum;
        irr = float3(mul_zs(shAccum.x, invShW), mul_zs(shAccum.y, invShW), mul_zs(shAccum.z, invShW));
        irr = select(irr > 1.0f, irr * irr, irr);
    }

    float invPi = asfloat(0x3ea2f983u);
    float3 diffuseGI = float3(
        mul_zs(expPair.x, mul_zs(invPi, irr.x)),
        mul_zs(expPair.x, mul_zs(invPi, irr.y)),
        mul_zs(expPair.x, mul_zs(invPi, irr.z))
    );

    // -------------------------------------------------------------------------
    // 8. Interior ambient fill + optional distant macro radiance map + diffuse store
    // -------------------------------------------------------------------------
    float3 macroCtrl = asfloat(raw380.Load3(raw_at(raw380Info.shift, 1860u))); // 0x744: intensity, _, heightExp
    float distantIntensity = macroCtrl.x;

    float4 fadeParams  = asfloat(cb0.Load4(cbv_at(cb0Info.base, 416u)));       // 0x1a0
    float  fadeBlend   = asfloat(cb0.Load(cbv_at(cb0Info.base, 472u)));        // 0x1d8
    float3 interiorAdd = asfloat(raw380.Load3(raw_at(raw380Info.shift, 2016u))); // 0x7e0

    float fadeA    = saturate(mad(linDepth, fadeParams.x, fadeParams.y));
    float fadeB    = saturate(mad(linDepth, fadeParams.z, fadeParams.w));
    float distFade = mad(fadeBlend, fadeB - fadeA, fadeA);
    diffuseGI = mad(interiorAdd, mul_zs(distFade, interiorF), diffuseGI);

    if (distantIntensity > 0.0f)
    {
        float2 heightFadeP  = asfloat(cb0.Load2(cbv_at(cb0Info.base, 432u)));         // 0x1b0
        float  heightExp    = macroCtrl.z;                                            // 0x74c
        float  macroMaxLod  = asfloat(cbF60.Load(cbv_at(cbF60Info.base, 2220u)));     // 0x8ac
        float4 macroUvXform = asfloat(cbF60.Load4(cbv_at(cbF60Info.base, 2224u)));    // 0x8b0
        float3 macroTint    = asfloat(raw3e0.Load3(raw_at(raw3e0Info.shift, 1276u))); // 0x4fc

        float hFade    = exp2(mul_zs(heightExp, log2(saturate(mad(worldZ, heightFadeP.x, heightFadeP.y)))));
        float macroLod = mul_zs(macroMaxLod, saturate(1.0f - hFade));
        float2 macroUV = float2(
            mad(macroUvXform.z, worldX, macroUvXform.x),
            mad(macroUvXform.w, worldY, macroUvXform.y)
        );

        Texture2D<float4> macroTex = ResourceDescriptorHeap[tbl0_slot(0xb80u)];
        float3 macroSample = macroTex.SampleLevel(samp1, macroUV, macroLod).xyz;

        float4 circleFade = asfloat(cbF60.Load4(cbv_at(cbF60Info.base, 2256u))); // 0x8d0
        float3 macroBase  = asfloat(cbF60.Load3(cbv_at(cbF60Info.base, 2884u))); // 0xb44

        float macroScale = mul_zs(distantIntensity, mul_zs(distFade, bentAO));
        float nzDiff = asfloat(0x3dcccccd) - N.z;
        float upFade = mad(saturate(1.0f - nzDiff), hFade, saturate(nzDiff));

        float3 macroCol = float3(
            mul_zs(mul_zs(macroTint.x, mad(macroSample.x, macroScale, macroBase.x)), upFade),
            mul_zs(mul_zs(macroTint.y, mad(macroSample.y, macroScale, macroBase.y)), upFade),
            mul_zs(mul_zs(macroTint.z, mad(macroSample.z, macroScale, macroBase.z)), upFade)
        );

        float radialMask = 1.0f;
        if (circleFade.z != -1.0f)
        {
            float2 dxy = float2(worldX - circleFade.x, worldY - circleFade.y);
            float r = sqrt(mad(dxy.x, dxy.x, dxy.y * dxy.y));
            float t = saturate(mul_zs(mad(circleFade.z, r, -circleFade.w), 1.0f / (1.0f - circleFade.w)));
            radialMask = mad(t * t, mad(-2.0f, t, 3.0f), asfloat(0x38d1b717u));
        }

        diffuseGI = mad(macroCol, radialMask, diffuseGI);
    }

    diffuseGI = float3(
        mul_zs(expPair.y, mul_zs(diffuseGI.x, canopyTint.x)),
        mul_zs(expPair.y, mul_zs(diffuseGI.y, canopyTint.y)),
        mul_zs(expPair.y, mul_zs(diffuseGI.z, canopyTint.z))
    );

    // Pre-fetch probeAtlas slot (Table 0 +0x9e0) before UAV stores avoid post-UAV t252 reloads
    uint probeAtlasSlot = tbl0_slot(0x9e0u);

    if (useRgb9e5 != 0u)
    {
        uint packed = packRGB9E5(diffuseGI);
        RWTexture2D<uint4> outU = ResourceDescriptorHeap[entry_slot(t1_hi.x)];
        outU[uint2(px, py)] = uint4(packed, packed, packed, packed);
    }
    else
    {
        RWTexture2D<float4> outF = ResourceDescriptorHeap[entry_slot(t1_160.w)];
        outF[uint2(px, py)] = float4(diffuseGI, 0.0f);
    }

    // -------------------------------------------------------------------------
    // 9. Packed AO / bent-normal-dot / fallback-flag metadata store (Table 1 +0x160)
    // -------------------------------------------------------------------------
    float aoExp = asfloat(cb0.Load(cbv_at(cb0Info.base, 128u))); // 0x080

    uint clampedBestProbe = min(uint(bestProbeIdx), MAX_ELEMENT);
    Buffer<float4> probeAOBuf = ResourceDescriptorHeap[entry_slot(t0_5c0.x)];
    uint probeAOByte = asuint(probeAOBuf[clampedBestProbe].y);

    Texture2D<uint4> matFlags2Tex = ResourceDescriptorHeap[entry_slot(t1_100.x)];
    uint matFlags2        = matFlags2Tex.Load(int3(px, py, 0)).y;
    uint hasClearcoatSpec = matFlags2 & 4u;
    bool hasPrimarySpec   = (((matFlags2 >> 3u) & 1u) == 1u);

    float probeAO  = exp2(mul_zs(aoExp, log2(mad(asfloat(0xbb808081u), float(probeAOByte), 1.0f))));
    float bentDotN = mad(mul_zs(shDir.z, bentLen), N.z,
                     mad(mul_zs(shDir.x, bentLen), N.x,
                         mul_zs(mul_zs(shDir.y, bentLen), N.y)));
    float aoMetric = saturate(mul_zs(asfloat(0x3f969696u), bentDotN));

    uint packedMeta = uint(mul_zs(15.0f, probeAO))
                    | (uint(mul_zs(7.0f, aoMetric)) << 4u)
                    | select(noValidProbe, 128u, 0u);
    RWTexture2D<float4> outMeta = ResourceDescriptorHeap[entry_slot(t1_160.x)];
    outMeta[uint2(px, py)] = float4(asfloat(packedMeta), 0.0f, 0.0f, 0.0f);

    // -------------------------------------------------------------------------
    // 10. Unified octahedral probe radiance atlas lookup (clearcoat + primary spec)
    // -------------------------------------------------------------------------
    float3 ccOut = float3(0.0f, 0.0f, 0.0f);

    if (or(hasClearcoatSpec != 0u, hasPrimarySpec))
    {
        // Load probe normal once and build Duff orthonormal basis (T1, T2, pN)
        uint pNormWord = raw460.Load(raw_at(raw460Info.shift, uint(bestProbeIdx) * 12u + 8u));
        float pnX = mad(asfloat(0x3c008081u), float(pNormWord & 255u), -1.0f);
        float pnY = mad(asfloat(0x3c008081u), float((pNormWord >> 8u) & 255u), -1.0f);
        float pnZ = mad(asfloat(0x3c008081u), float((pNormWord >> 16u) & 255u), -1.0f);
        float pnInvLen = rsqrt(mad(pnZ, pnZ, mad(pnX, pnX, pnY * pnY)));
        float3 pN = float3(mul_zs(pnInvLen, pnX), mul_zs(pnInvLen, pnY), mul_zs(pnZ, pnInvLen));

        float sgn  = select(pN.z >= 0.0f, 1.0f, -1.0f);
        float invZ = 1.0f / mad(pnZ, pnInvLen, sgn);
        float ay   = mul_zs(pN.y, invZ);
        float ax   = mul_zs(invZ, pN.x);
        float bxy  = mul_zs(ay, pN.x);
        float bx   = mul_zs(sgn, pN.x);

        float3 T1 = float3(mad(ax, bx, -1.0f), mul_zs(sgn, bxy), bx);
        float3 T2 = float3(bxy, mad(ay, pN.y, -sgn), pN.y);

        float  specRoughBias = asfloat(cb0.Load(cbv_at(cb0Info.base, 260u)));          // 0x104
        float2 invAtlasSize  = asfloat(raw380.Load2(raw_at(raw380Info.shift, 1812u))); // 0x714
        Texture2D<float4> probeAtlasTex = ResourceDescriptorHeap[probeAtlasSlot];

        float tileOriginX = float((uint(bestProbeIdx) << 3u) & 0x7F8u);
        float tileOriginY = float((uint(bestProbeIdx) >> 5u) & 0x07FFFFF8u);

        uint sp      = select(hasClearcoatSpec != 0u, 0u, 1u);
        uint endPass = select(hasPrimarySpec, 2u, 1u);

        [loop]
        do
        {
            float3 surfN;
            float  surfRough;
            if (sp == 0u)
            {
                Texture2D<float4> ccGbufTex = ResourceDescriptorHeap[entry_slot(t1_100.z)];
                float4 ccGbuf = ccGbufTex.Load(int3(px, py, 0));
                surfN     = decodeOct12(ccGbuf.xyz);
                surfRough = max(asfloat(0x3a83126fu), ccGbuf.w * ccGbuf.w);
            }
            else
            {
                surfN     = N;
                surfRough = roughness;
            }

            // Reflect viewDir about surfN and transform into probe local tangent frame
            float twoDotVN = mad(viewDir.z, surfN.z, mad(viewDir.x, surfN.x, mul_zs(viewDir.y, surfN.y))) * 2.0f;
            float3 refl = mad(surfN, -twoDotVN, viewDir);

            float localX = mad(T1.z, refl.z, mad(T1.y, refl.y, mul_zs(T1.x, refl.x)));
            float localY = mad(T2.z, refl.z, mad(T2.y, refl.y, mul_zs(T2.x, refl.x)));
            float localZ = mad(pN.z, refl.z, mad(pN.y, refl.y, mul_zs(pN.x, refl.x)));

            // Clarberg equal-area octahedral mapping
            float absX  = abs(localX);
            float absY  = abs(localY);
            float maxXY = max(absX, absY);
            float minXY = min(absX, absY);
            float rad   = sqrt(1.0f - abs(localZ));
            float ratio = mul_zs(minXY, 1.0f / (maxXY + asfloat(0x1f800000u)));

            float poly = mad(ratio, asfloat(0xbccdf082u), asfloat(0x3d2ba368u));
            poly = mad(poly, ratio, asfloat(0x3db4962eu));
            poly = mad(poly, ratio, asfloat(0xbe7d450eu));
            poly = mad(poly, ratio, asfloat(0x3bc9c25au));
            poly = mad(poly, ratio, asfloat(0x3f22dfbeu));
            float phi = select(absX < absY,
                               mad(-poly, ratio, asfloat(0x3f7fffbcu)),
                               mad( poly, ratio, asfloat(0x36887c4bu)));

            float uPos = mad(rad, -phi, rad);
            float vPos = mul_zs(phi, rad);
            float uNeg = mad(-phi, rad, 1.0f);
            float vNeg = 1.0f - uPos;

            bool zNeg = (localZ < 0.0f);
            float su = asfloat(select(zNeg, asuint(uNeg), asuint(uPos)) ^ (asuint(localX) & 0x80000000u));
            float sv = asfloat(select(zNeg, asuint(vNeg), asuint(vPos)) ^ (asuint(localY) & 0x80000000u));

            float octU = mad(sv + su, 0.5f, 0.5f);
            float octV = mad(su - sv, 0.5f, 0.5f);

            // 2-mip clamped trilinear probe atlas sample
            float rClamped = max(0.0f, mad(specRoughBias, surfRough, -0.125f));
            float mipF     = min(2.0f, log2(mad(8.0f, rClamped, 1.0f)));
            float mip0     = min(3.0f, floor(mipF));
            float mip1     = min(3.0f, mip0 + 1.0f);
            float mipFrac  = frac(mipF);
            mipFrac = select(mipFrac >= 1.0f, asfloat(0x3f7fffffu), mipFrac);

            float res0 = float(8u >> (uint(mip0) & 31u));
            float res1 = float(8u >> (uint(mip1) & 31u));
            float u0 = clamp(mul_zs(octU, res0), 0.5f, res0 - 0.5f);
            float v0 = clamp(mul_zs(octV, res0), 0.5f, res0 - 0.5f);
            float u1 = clamp(mul_zs(octU, res1), 0.5f, res1 - 0.5f);
            float v1 = clamp(mul_zs(octV, res1), 0.5f, res1 - 0.5f);

            float invRes0 = 1.0f / res0;
            float invRes1 = 1.0f / res1;
            float2 atlasUV0 = float2(
                mul_zs(invAtlasSize.x, mad(mul_zs(8.0f, u0), invRes0, tileOriginX)),
                mul_zs(invAtlasSize.y, mad(mul_zs(8.0f, v0), invRes0, tileOriginY))
            );
            float2 atlasUV1 = float2(
                mul_zs(invAtlasSize.x, mad(mul_zs(8.0f, u1), invRes1, tileOriginX)),
                mul_zs(invAtlasSize.y, mad(mul_zs(8.0f, v1), invRes1, tileOriginY))
            );

            float3 c0 = probeAtlasTex.SampleLevel(samp0, atlasUV0, mip0).xyz;
            float3 c1 = probeAtlasTex.SampleLevel(samp0, atlasUV1, mip1).xyz;
            float3 specRad = mad(c1 - c0, mipFrac, c0);

            if (sp == 0u)
            {
                float dScaled = min(10.0f, mul_zs(asfloat(0x3ca3d70au), linDepth));
                float ep = exp2(asfloat(0x3fb8aa3bu) * dScaled);
                float em = exp2(mad(asfloat(0xbfb8aa3bu), dScaled, 0.0f));
                float th = saturate((ep - em) * (1.0f / (ep + em)));
                float aoPow  = max(cb0_0e0.z, mul_zs(cb0_0e0.w, th * th));
                float specAO = exp2(mul_zs(log2(saturate(aoMetric)), aoPow));
                ccOut = float3(mul_zs(specRad.x, specAO), mul_zs(specRad.y, specAO), mul_zs(specRad.z, specAO));
            }
            else
            {
                RWTexture2D<float4> uavSpec = ResourceDescriptorHeap[entry_slot(t1_160.z)];
                uavSpec[uint2(px, py)] = float4(specRad, 0.0f);
            }
            ++sp;
        }
        while (sp < endPass);
    }

    RWTexture2D<float4> uavCC = ResourceDescriptorHeap[entry_slot(t1_160.y)];
    uavCC[uint2(px, py)] = float4(ccOut, 0.0f);

    // -------------------------------------------------------------------------
    // 11. Half-res even-pixel probe distance feedback pack (Table 1 +0x200)
    // -------------------------------------------------------------------------
    if (((px | py) & 1u) == 0u)
    {
        uint2 p01 = raw460.Load2(raw_at(raw460Info.shift, uint(bestProbeIdx) * 12u));
        float pNdcX = mad(twoInvW, float(p01.x & 8191u) + 0.5f, -1.0f);
        float pNdcY = mad(-twoInvH, float((p01.x >> 13u) & 8191u) + 0.5f, 1.0f);
        float pRayZ = mad(rv2.x, pNdcX, mad(pNdcY, rv2.y, rv2.z));

        float zRange = asfloat(cbF60.Load(cbv_at(cbF60Info.base, 2764u))); // 0xacc
        Buffer<float4> probeDistBuf = ResourceDescriptorHeap[entry_slot(t1_lo.x)];
        uint distWord = asuint(probeDistBuf[clampedBestProbe].x);

        float f0 = saturate(mul_zs(asfloat(0x3c820821u), float(distWord & 63u)));
        float f1 = saturate(mul_zs(asfloat(0x3d042108u), float((distWord >> 6u) & 31u)));
        float f2 = saturate(mul_zs(asfloat(0x3d042108u), float((distWord >> 11u) & 31u)));

        float newV0 = saturate(mul_zs(mad(zRange, f0, mad(-pRayZ, asfloat(p01.y), relZ)), 1.0f / zRange));
        uint packed16 = uint(mul_zs(63.0f, newV0))
                      | (uint(mul_zs(31.0f, f1)) << 6u)
                      | (uint(mul_zs(31.0f, f2)) << 11u);

        RWTexture2D<uint4> uavHalf = ResourceDescriptorHeap[entry_slot(t1_hi.y)];
        uavHalf[uint2((px + 1u) >> 1u, (py + 1u) >> 1u)] = uint4(packed16, packed16, packed16, packed16);
    }
}
