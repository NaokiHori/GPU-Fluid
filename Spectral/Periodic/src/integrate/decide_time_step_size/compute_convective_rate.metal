#include <metal_stdlib>

using namespace metal;

// estimate of the largest eigenvalue of the advection operator:
//   |ux| kx_max + |uy| ky_max, where k_max is the largest retained wavenumber
kernel void compute_convective_rate(
    device const float * const ux [[buffer(0)]],
    device const float * const uy [[buffer(1)]],
    device float * const convective_rate_maxs [[buffer(2)]],
    uint2 id [[thread_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_index [[simdgroup_index_in_threadgroup]],
    uint simds_per_threadgroup [[simdgroups_per_threadgroup]],
    uint2 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint2 threadgroups_per_grid [[threadgroups_per_grid]]
) {
  const uint i = id.x;
  const uint j = id.y;
  float convective_rate = 0.f;
  if (i < NX && j < NY) {
    convective_rate = fabs(ux[j * NX + i]) * float(KX_MAX) + fabs(uy[j * NX + i]) * float(KY_MAX);
  }
  // reduce within each SIMD group first (no barrier, no threadgroup memory needed),
  //   then reduce the partial results of all SIMD groups by the first SIMD group
  // NOTE: MAX_SIMD_GROUPS is passed by the host, which validates the number of SIMD groups in a threadgroup
  threadgroup float partial_maxs[MAX_SIMD_GROUPS];
  const float simd_max_value = simd_max(convective_rate);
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
      convective_rate_maxs[group_index] = group_max;
    }
  }
}
