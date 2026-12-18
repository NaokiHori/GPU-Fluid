#include <metal_stdlib>

using namespace metal;

// vorticity: duy / dx - dux / dy = i kx uy - i ky ux
// SCALE converts the normalization of the simulation (number of grid points) to that of the image (number of pixels)
kernel void compute_vorticity(
    device const float2 * const ux [[buffer(0)]],
    device const float2 * const uy [[buffer(1)]],
    device float2 * const vorticity [[buffer(2)]],
    uint2 id [[thread_position_in_grid]]
) {
  const int i = id.x;
  const int j = id.y;
  if (NKX <= i || NKY <= j) {
    return;
  }
  const int ky_index = j <= KY ? j : j - NKY;
  const float kx = float(DKX) * float(i);
  const float ky = float(DKY) * float(ky_index);
  const float2 value = float(SCALE) * (kx * uy[j * NKX + i] - ky * ux[j * NKX + i]);
  // multiply i: i (a + i b) = - b + i a
  vorticity[j * NKX + i] = float2(- value.y, value.x);
}

inline float3 colormap(
    const float value
) {
  const float clamped = clamp(value, -1.f, 1.f);
  return 0.f < clamped
    ? float3(1.f, 0.5f, 0.1f) * clamped
    : - float3(0.1f, 0.5f, 1.f) * clamped;
}

kernel void colormap(
    device const float * const vorticity [[buffer(0)]],
    device packed_uchar3 * const image [[buffer(1)]],
    uint2 id [[thread_position_in_grid]]
) {
  const uint i = id.x;
  const uint j = id.y;
  if (WIDTH <= i || HEIGHT <= j) {
    return;
  }
  const float3 color = colormap(vorticity[j * WIDTH + i] / float(VORTICITY_RANGE));
  image[j * WIDTH + i] = uchar3(255.f * saturate(color));
}
