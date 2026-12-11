// Hand-written HLSL replacement for 5a503d418a1b63b6
// (PS_PropFoliageDeferredTo_GBuffer_490a951c_Wrapped).

#include "view_heap_layout.hlsli"
#define FG_T1_DRAW_ID_OFF 0x0060u
#define FG_T1_JITTER_OFF  0x00c0u
#define FG_T1_CAM_OFF     0x0140u
#define FG_T1_DITHER_OFF  0x0020u
#define FG_CB_MAT_DELTA   0x0010u
#include "foliage_gbuffer_common.hlsli"
