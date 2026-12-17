#include <metal_stdlib>

using namespace metal;

kernel void check_divergence(
    device const float * const x_center_scale_factors [[buffer(0)]],
    device const float * const y_center_scale_factors [[buffer(1)]],
    device const float * const ux [[buffer(2)]],
    device const float * const uy [[buffer(3)]],
    device float * const divergence_sums [[buffer(4)]],
    device float * const divergence_maxs [[buffer(5)]],
    uint2 id [[thread_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_index [[simdgroup_index_in_threadgroup]],
    uint simds_per_threadgroup [[simdgroups_per_threadgroup]],
    uint2 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint2 threadgroups_per_grid [[threadgroups_per_grid]]
) {
  const uint i = id.x + 1;
  const uint j = id.y + 1;
  float divergence_sum = 0.f;
  float divergence_max = 0.f;
  if (i <= NX && j <= NY) {
    const float hx = x_center_scale_factors[i];
    const float hy = y_center_scale_factors[j];
    const float duxdx = 1.f / hx * (
        - ux[(j    ) * (NX + 2) + (i    )]
        + ux[(j    ) * (NX + 2) + (i + 1)]
    );
    const float duydy = 1.f / hy * (
        - uy[(j    ) * (NX + 2) + (i    )]
        + uy[(j + 1) * (NX + 2) + (i    )]
    );
    const float divergence = duxdx + duydy;
    divergence_sum = divergence * hx * hy;
    divergence_max = fabs(divergence);
  }
  // reduce within each SIMD group first (no barrier, no threadgroup memory needed),
  //   then reduce the partial results of all SIMD groups by the first SIMD group
  // NOTE: MAX_SIMD_GROUPS is passed by the host, which validates the number of SIMD groups in a threadgroup
  threadgroup float partial_sums[MAX_SIMD_GROUPS];
  threadgroup float partial_maxs[MAX_SIMD_GROUPS];
  const float simd_sum_value = simd_sum(divergence_sum);
  const float simd_max_value = simd_max(divergence_max);
  if (0 == simd_lane) {
    partial_sums[simd_index] = simd_sum_value;
    partial_maxs[simd_index] = simd_max_value;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (0 == simd_index) {
    // 0 is the identity of both sum and max (of non-negative values)
    const float group_sum = simd_sum(simd_lane < simds_per_threadgroup ? partial_sums[simd_lane] : 0.f);
    const float group_max = simd_max(simd_lane < simds_per_threadgroup ? partial_maxs[simd_lane] : 0.f);
    if (0 == simd_lane) {
      const uint group_index
        = threadgroup_position_in_grid.y
        * threadgroups_per_grid.x
        + threadgroup_position_in_grid.x;
      divergence_sums[group_index] = group_sum;
      divergence_maxs[group_index] = group_max;
    }
  }
}
