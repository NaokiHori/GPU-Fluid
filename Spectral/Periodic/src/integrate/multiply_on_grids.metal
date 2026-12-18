#include <metal_stdlib>

using namespace metal;

kernel void multiply_on_grids(
    device const float * const a [[buffer(0)]],
    device const float * const b [[buffer(1)]],
    device float * const out [[buffer(2)]],
    uint n [[thread_position_in_grid]]
) {
  if (NITEMS <= n) {
    return;
  }
  out[n] = a[n] * b[n];
}
