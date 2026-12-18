#include <metal_stdlib>

using namespace metal;

// multiply i k
// i k (a + i b) = k (- b + i a)
inline float2 multiply_imaginary_unit(
    const float k,
    const float2 value
) {
  return k * float2(- value.y, value.x);
}

kernel void compute_x_derivative(
    device const float2 * const src [[buffer(0)]],
    device float2 * const dst [[buffer(1)]],
    uint2 id [[thread_position_in_grid]]
) {
  const int i = id.x;
  const int j = id.y;
  if (NKX <= i || NKY <= j) {
    return;
  }
  const float kx = float(DKX) * float(i);
  dst[j * NKX + i] = multiply_imaginary_unit(kx, src[j * NKX + i]);
}

kernel void compute_y_derivative(
    device const float2 * const src [[buffer(0)]],
    device float2 * const dst [[buffer(1)]],
    uint2 id [[thread_position_in_grid]]
) {
  const int i = id.x;
  const int j = id.y;
  if (NKX <= i || NKY <= j) {
    return;
  }
  const int ky_index = j <= KY ? j : j - NKY;
  const float ky = float(DKY) * float(ky_index);
  dst[j * NKX + i] = multiply_imaginary_unit(ky, src[j * NKX + i]);
}
