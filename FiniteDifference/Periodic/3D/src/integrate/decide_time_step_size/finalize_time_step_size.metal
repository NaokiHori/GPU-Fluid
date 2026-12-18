#include <metal_stdlib>

using namespace metal;

kernel void finalize_time_step_size(
    constant const float &safety_factor [[buffer(0)]],
    constant const float &maximum_dt [[buffer(1)]],
    constant const uint &batch_index [[buffer(2)]],
    device const float * const convective_rate_maxs [[buffer(3)]],
    device float * const dt [[buffer(4)]],
    device float * const dt_history [[buffer(5)]],
    uint thread_index_in_threadgroup [[thread_index_in_threadgroup]],
    uint threads_per_threadgroup [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_index [[simdgroup_index_in_threadgroup]],
    uint simds_per_threadgroup [[simdgroups_per_threadgroup]]
) {
  float local_max = 0.f;
  for (uint g = thread_index_in_threadgroup; g < NUM_GROUPS; g += threads_per_threadgroup) {
    local_max = max(local_max, convective_rate_maxs[g]);
  }
  // reduce within each SIMD group first (no barrier, no threadgroup memory needed),
  //   then reduce the partial results of all SIMD groups by the first SIMD group
  // NOTE: MAX_SIMD_GROUPS is passed by the host, which validates the number of SIMD groups in a threadgroup
  threadgroup float partial_maxs[MAX_SIMD_GROUPS];
  const float simd_max_value = simd_max(local_max);
  if (0 == simd_lane) {
    partial_maxs[simd_index] = simd_max_value;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (0 == simd_index) {
    // values are non-negative, thus 0 is the identity of max
    const float max_rate = simd_max(simd_lane < simds_per_threadgroup ? partial_maxs[simd_lane] : 0.f);
    if (0 == simd_lane) {
      // zero velocity: fall back to the upper bound
      const float value = 0.f < max_rate ? min(safety_factor / max_rate, maximum_dt) : maximum_dt;
      *dt = value;
      dt_history[batch_index] = value;
    }
  }
}
