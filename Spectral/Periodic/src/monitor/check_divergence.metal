#include <metal_stdlib>

using namespace metal;

// maximum of divergence over all wavenumbers
kernel void check_divergence(
    device const float2 * const ux [[buffer(0)]],
    device const float2 * const uy [[buffer(1)]],
    device float * const divergence_maxs [[buffer(2)]],
    uint2 id [[thread_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_index [[simdgroup_index_in_threadgroup]],
    uint simds_per_threadgroup [[simdgroups_per_threadgroup]],
    uint2 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint2 threadgroups_per_grid [[threadgroups_per_grid]]
) {
  const int i = id.x;
  const int j = id.y;
  float divergence_max = 0.f;
  if (i < NKX && j < NKY) {
    const int ky_index = j <= KY ? j : j - NKY;
    const float kx = float(DKX) * float(i);
    const float ky = float(DKY) * float(ky_index);
    // imaginary unit does not change the magnitude
    divergence_max = float(SCALE) * length(kx * ux[j * NKX + i] + ky * uy[j * NKX + i]);
  }
  // reduce within each SIMD group first (no barrier, no threadgroup memory needed),
  //   then reduce the partial results of all SIMD groups by the first SIMD group
  // NOTE: MAX_SIMD_GROUPS is passed by the host, which validates the number of SIMD groups in a threadgroup
  threadgroup float partial_maxs[MAX_SIMD_GROUPS];
  const float simd_max_value = simd_max(divergence_max);
  if (0 == simd_lane) {
    partial_maxs[simd_index] = simd_max_value;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (0 == simd_index) {
    // values are non-negative, thus 0 is the identity of max
    const float group_max = simd_max(simd_lane < simds_per_threadgroup ? partial_maxs[simd_lane] : 0.f);
    if (0 == simd_lane) {
      const uint group_index
        = threadgroup_position_in_grid.y
        * threadgroups_per_grid.x
        + threadgroup_position_in_grid.x;
      divergence_maxs[group_index] = group_max;
    }
  }
}
