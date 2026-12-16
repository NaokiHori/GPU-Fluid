#include <metal_stdlib>

using namespace metal;

kernel void solve_tridiagonal_system(
    device const float * const lower_diagonals [[buffer(0)]],
    device const float * const upper_diagonals [[buffer(1)]],
    device const float * const inverse_values [[buffer(2)]],
    device float2 * const values [[buffer(3)]],
    uint2 id [[thread_position_in_grid]]
) {
  const uint32_t i = id.x;
  const uint32_t j = id.y;
  const uint32_t nxh = NX / 2 + 1;
  if (nxh <= i || NY <= j) {
    return;
  }
#define VALUES(k) values[((k) * (NY) + (j)) * (nxh) + (i)]
#define INVERSE_VALUES(k) inverse_values[((k) * (NY) + (j)) * (nxh) + (i)]
  // forward sweep
  VALUES(0) *= INVERSE_VALUES(0);
  for (int k = 1; k < NZ; k++) {
    const float lower_diagonal = lower_diagonals[k];
    VALUES(k) = fma(- lower_diagonal, VALUES(k - 1), VALUES(k)) * INVERSE_VALUES(k);
  }
  // backward substitution
  for (int k = NZ - 2; k >= 0; k--) {
    const float upper_diagonal = upper_diagonals[k];
    VALUES(k) = fma(- upper_diagonal * INVERSE_VALUES(k), VALUES(k + 1), VALUES(k));
  }
}

