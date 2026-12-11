// Hand-written HLSL replacement for 19e772d858b4a688
// (PS_PropFoliageDeferredTo_GBuffer_490a951c_Wrapped).

#include "view_heap_layout.hlsli"
#define FG_T1_DRAW_ID_OFF 0x0040u
#define FG_T1_JITTER_OFF  0x00a0u
#define FG_T1_CAM_OFF     0x0100u
#define FG_T1_DITHER_OFF  0x0000u
#define FG_CB_MAT_DELTA   0x0010u
#include "foliage_gbuffer_common.hlsli"
