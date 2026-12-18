#include <metal_stdlib>

using namespace metal;

// g := alpha g + q dt
// p := p + beta g
// p := p exp(- C gamma dt)
// g := g exp(- C gamma dt)
kernel void runge_kutta_update(
    constant const float * const coefficients [[buffer(0)]],
    device const float * const dt [[buffer(1)]],
    device const float * const integrating_factor_coefficients [[buffer(2)]],
    device const float2 * const q [[buffer(3)]],
    device float2 * const p [[buffer(4)]],
    device float2 * const g [[buffer(5)]],
    uint n [[thread_position_in_grid]]
) {
  if (NITEMS <= n) {
    return;
  }
  const float alpha = coefficients[0];
  const float beta = coefficients[1];
  const float gamma = coefficients[2];
  const float dt_value = *dt;
  const float2 gradient = alpha * g[n] + q[n] * dt_value;
  const float2 value = p[n] + beta * gradient;
  const float factor = exp(- integrating_factor_coefficients[n] * gamma * dt_value);
  p[n] = value * factor;
  g[n] = gradient * factor;
}
