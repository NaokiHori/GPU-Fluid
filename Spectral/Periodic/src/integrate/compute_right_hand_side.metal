#include <metal_stdlib>

using namespace metal;

// advection terms
//   adv_x = - d (ux ux) / dx - d (ux uy) / dy
//   adv_y = - d (ux uy) / dx - d (uy uy) / dy
// are projected to the divergence-free space:
//   rhs = adv - k (k . adv) / k^2
kernel void compute_right_hand_side(
    device const float2 * const spec_duxuxdx [[buffer(0)]],
    device const float2 * const spec_duxuydx [[buffer(1)]],
    device const float2 * const spec_duyuxdy [[buffer(2)]],
    device const float2 * const spec_duyuydy [[buffer(3)]],
    device float2 * const right_hand_side_ux [[buffer(4)]],
    device float2 * const right_hand_side_uy [[buffer(5)]],
    uint2 id [[thread_position_in_grid]]
) {
  const int i = id.x;
  const int j = id.y;
  if (NKX <= i || NKY <= j) {
    return;
  }
  const int n = j * NKX + i;
  const int ky_index = j <= KY ? j : j - NKY;
  const float kx = float(DKX) * float(i);
  const float ky = float(DKY) * float(ky_index);
  // the mean (k = 0) is not modified
  const float k_square = kx * kx + ky * ky;
  const float k_square_inverse = 0.f < k_square ? 1.f / k_square : 0.f;
  const float2 advx = - spec_duxuxdx[n] - spec_duyuxdy[n];
  const float2 advy = - spec_duxuydx[n] - spec_duyuydy[n];
  const float2 k_adv = kx * advx + ky * advy;
  right_hand_side_ux[n] = advx - kx * k_square_inverse * k_adv;
  right_hand_side_uy[n] = advy - ky * k_square_inverse * k_adv;
}
