#include <metal_stdlib>

using namespace metal;

#define UX(i, j, k) ux[((k) * (NY + 2) + (j)) * (NX + 2) + (i)]
#define UY(i, j, k) uy[((k) * (NY + 2) + (j)) * (NX + 2) + (i)]
#define UZ(i, j, k) uz[((k) * (NY + 2) + (j)) * (NX + 2) + (i)]

kernel void compute_convective_rate(
    device const float * const z_center_scale_factors [[buffer(0)]],
    device const float * const ux [[buffer(1)]],
    device const float * const uy [[buffer(2)]],
    device const float * const uz [[buffer(3)]],
    device float * const convective_rate_maxs [[buffer(4)]],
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
  float convective_rate_max = 0.f;
  if (i <= NX && j <= NY && k <= NZ) {
    const float hz = z_center_scale_factors[k];
    const float ux_max = max(
        fabs(UX(i    , j, k)),
        fabs(UX(i + 1, j, k))
    );
    const float uy_max = max(
        fabs(UY(i, j    , k)),
        fabs(UY(i, j + 1, k))
    );
    const float uz_max = max(
        fabs(UZ(i, j, k    )),
        fabs(UZ(i, j, k + 1))
    );
    convective_rate_max = ux_max / HX + uy_max / HY + uz_max / hz;
  }
  // reduce within each SIMD group first (no barrier, no threadgroup memory needed),
  //   then reduce the partial results of all SIMD groups by the first SIMD group
  // NOTE: MAX_SIMD_GROUPS is passed by the host, which validates the number of SIMD groups in a threadgroup
  threadgroup float partial_maxs[MAX_SIMD_GROUPS];
  const float simd_max_value = simd_max(convective_rate_max);
  if (0 == simd_lane) {
    partial_maxs[simd_index] = simd_max_value;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (0 == simd_index) {
    // values are non-negative, thus 0 is the identity of max
    const float group_max = simd_max(simd_lane < simds_per_threadgroup ? partial_maxs[simd_lane] : 0.f);
    if (0 == simd_lane) {
      const uint group_index
        = (threadgroup_position_in_grid.z * threadgroups_per_grid.y + threadgroup_position_in_grid.y)
        * threadgroups_per_grid.x
        + threadgroup_position_in_grid.x;
      convective_rate_maxs[group_index] = group_max;
    }
  }
}
