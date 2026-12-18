#include <metal_stdlib>

using namespace metal;

// spectral array: [NKY][NKX], where
//   - x: kx = 0, 1, ..., KX
//   - y: ky = 0, 1, ..., KY, - KY, ..., - 1
// FFT array (output of real-to-Hermitian FFT): [NY][NXH], where
//   - x: kx = 0, 1, ..., NX / 2
//   - y: ky = 0, 1, ..., NY / 2 - 1, - NY / 2, ..., - 1
// Nyquist frequencies are never used to keep the Hermitian symmetry

// spectral array -> FFT array
kernel void pad_spectral(
    device const float2 * const spectral [[buffer(0)]],
    device float2 * const fft [[buffer(1)]],
    uint2 id [[thread_position_in_grid]]
) {
  const int i = id.x;
  const int j = id.y;
  if (NXH <= i || NY <= j) {
    return;
  }
  // signed wavenumber index in y
  const int ky = j <= NY / 2 ? j : j - NY;
  const bool is_available = i <= KX && i < NX / 2 && abs(ky) <= KY && abs(ky) < NY / 2;
  // default value for zero padding
  float2 value = float2(0.f);
  if (is_available) {
    const int jc = 0 <= ky ? ky : ky + NKY;
    value = spectral[jc * NKX + i] * float(SCALE);
  }
  fft[j * NXH + i] = value;
}

// FFT array -> spectral array
kernel void clip_spectral(
    device const float2 * const fft [[buffer(0)]],
    device float2 * const spectral [[buffer(1)]],
    uint2 id [[thread_position_in_grid]]
) {
  const int i = id.x;
  const int jc = id.y;
  if (NKX <= i || NKY <= jc) {
    return;
  }
  const int ky = jc <= KY ? jc : jc - NKY;
  const bool is_available = i < NX / 2 && abs(ky) < NY / 2;
  float2 value = float2(0.f);
  if (is_available) {
    const int j = 0 <= ky ? ky : ky + NY;
    value = fft[j * NXH + i];
  }
  spectral[jc * NKX + i] = value;
}
