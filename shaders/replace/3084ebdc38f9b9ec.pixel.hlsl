// Hand-written HLSL replacement for 3084ebdc38f9b9ec (PS_CascadeShadows_texture_a14f0f80,
// alpha-tested cascade shadow pixel shader — eliminates wave64 live-quad emulation).
//
// Interface (matches the translated console pixel shader):
//   - Root constants b0 space0 (16 dwords: ud2.x = table0, ud2.y = table1, ud3.z = mat byte offset)
//   - Host descriptor table t252 space1 (slot table) and t253 (raw-view shifts) space1
//   - Inputs: SV_Position (reg 0), TEXCOORD0 (float2, reg 1), COLOR0 (float4, reg 2)
//   - Outputs: none (depth-only alpha-test discard)

#include "view_heap_layout.hlsli"

cbuffer RootCB : register(b0, space0) {
    uint4 ud0;
    uint4 ud1;
    uint4 ud2;
    uint4 ud3;
};

ByteAddressBuffer t_views  : register(t252, space1);
ByteAddressBuffer t_shifts : register(t253, space1);

static const uint CS_MAX_BYTE = 2147483584u;

static ByteAddressBuffer open_raw(uint base, uint off, out uint shift) {
    uint word = t_views.Load(((base + off) >> 5u) << 2u);
    bool in_heap = (word >> 31u) != 0u;
    shift = select(in_heap, word << 4u, t_shifts.Load(min(word, 2097151u) << 2u));
    return ResourceDescriptorHeap[select(in_heap, HEAP_VIEW_SLOT, min(word, NULL_SLOT))];
}

static uint raw_addr(uint shift, uint off) {
    uint sum = shift + off;
    uint res = select(sum < shift, off, sum);
    return min(res, CS_MAX_BYTE);
}

static float mul_zs(float a, float b) {
    return select((a == 0.0f) | (b == 0.0f), 0.0f, a * b);
}

void main(
    float4 sv_pos : SV_Position,
    float2 uv     : TEXCOORD0,
    float4 col    : COLOR0)
{
    const uint t0 = ud2.x;
    const uint t1 = ud2.y;

    uint sh_mat, sh_scale, sh_thresh;
    ByteAddressBuffer b_mat    = open_raw(t0, 0x0740u, sh_mat);
    ByteAddressBuffer b_scale  = open_raw(t1, 0x0020u, sh_scale);
    ByteAddressBuffer b_thresh = open_raw(t0, 0x0400u, sh_thresh);

    uint  tex_slot = b_mat.Load(raw_addr(sh_mat, ud3.z & ~3u)) & 0x07ffffffu;
    float scale    = asfloat(b_scale.Load(min(sh_scale, CS_MAX_BYTE)));
    float thresh   = asfloat(b_thresh.Load(raw_addr(sh_thresh, 0x10u)));

    Texture2D<float4> tex  = ResourceDescriptorHeap[min(tex_slot, TITLE_LIMIT)];
    SamplerState      samp = SamplerDescriptorHeap[67];

    float tex_a = tex.Sample(samp, uv).w;
    float alpha = mul_zs(mul_zs(col.w, scale) * 2.0f, tex_a);
    if (thresh > alpha) {
        discard;
    }
}
