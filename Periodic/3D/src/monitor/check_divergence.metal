#include <metal_stdlib>

using namespace metal;

#define UX(i, j, k) ux[((k) * (NY + 2) + (j)) * (NX + 2) + (i)]
#define UY(i, j, k) uy[((k) * (NY + 2) + (j)) * (NX + 2) + (i)]
#define UZ(i, j, k) uz[((k) * (NY + 2) + (j)) * (NX + 2) + (i)]

kernel void check_divergence(
    device const float * const z_center_scale_factors [[buffer(0)]],
    device const float * const ux [[buffer(1)]],
    device const float * const uy [[buffer(2)]],
    device const float * const uz [[buffer(3)]],
    device float * const divergence_sums [[buffer(4)]],
    device float * const divergence_maxs [[buffer(5)]],
    uint3 id [[thread_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_index [[simdgroup_index_in_threadgroup]],
    uint simds_per_threadgroup [[simdgroups_per_threadgroup]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 threadgroups_per_grid [[threadgroups_per_grid]]
) {
  const uint i = id.x + 1;
  const uint j = id.y + 1;
  const uint k = id.z + 1;
  float divergence_sum = 0.f;
  float divergence_max = 0.f;
  if (i <= NX && j <= NY && k <= NZ) {
    const float hz = z_center_scale_factors[k];
    const float duxdx = 1.f / HX * (
        - UX(i    , j, k)
        + UX(i + 1, j, k)
    );
    const float duydy = 1.f / HY * (
        - UY(i, j    , k)
        + UY(i, j + 1, k)
    );
    const float duzdz = 1.f / hz * (
        - UZ(i, j, k    )
        + UZ(i, j, k + 1)
    );
    const float divergence = duxdx + duydy + duzdz;
    divergence_sum = divergence * HX * HY * hz;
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
        = (threadgroup_position_in_grid.z * threadgroups_per_grid.y + threadgroup_position_in_grid.y)
        * threadgroups_per_grid.x
        + threadgroup_position_in_grid.x;
      divergence_sums[group_index] = group_sum;
      divergence_maxs[group_index] = group_max;
    }
  }
}
