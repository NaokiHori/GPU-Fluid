#include <metal_stdlib>

using namespace metal;

kernel void factorize_implicit_x(
    constant const float * const off_diagonal_prefactors [[buffer(0)]],
    device const float * const dt [[buffer(1)]],
    // [ux: 0, uy: 1, temperature: 2][NX], ux only uses the first NX - 1 items
    device const float * const lower_diagonals [[buffer(2)]],
    device const float * const upper_diagonals [[buffer(3)]],
    device float * const factorized_lower_diagonals [[buffer(4)]],
    device float * const factorized_upper_diagonals [[buffer(5)]],
    device float * const factorized_pivots_inv [[buffer(6)]],
    // [runge_kutta_step][ux: 0, uy: 1, temperature: 2]
    uint n [[thread_position_in_grid]]
) {
  if (N_RUNGE_KUTTA_STEPS * N_FIELDS <= n) {
    return;
  }
  const uint field = n % N_FIELDS;
  // ux is defined on cell faces, whose wall-normal size is smaller by one
  const uint nx = 0 == field ? NX - 1 : NX;
  const float off_diagonal_prefactor = off_diagonal_prefactors[n] * *dt;
  device const float * const field_lower_diagonals = lower_diagonals + field * NX;
  device const float * const field_upper_diagonals = upper_diagonals + field * NX;
  device float * const lowers = factorized_lower_diagonals + n * NX;
  device float * const uppers = factorized_upper_diagonals + n * NX;
  device float * const pivots_inv = factorized_pivots_inv + n * NX;
  float upper_previous = 0.f;
  for (uint i = 0; i < nx; i++) {
    const float lower_diagonal = off_diagonal_prefactor * field_lower_diagonals[i]; // NOTE: to impose BC at i = 0
    const float upper_diagonal = off_diagonal_prefactor * field_upper_diagonals[i]; // NOTE: to impose BC at i = nx - 1
    const float main_diagonal = 1.f - lower_diagonal - upper_diagonal;
    // NOTE: assuming full rank matrix
    const float pivot_inv = 1.f / (0 == i ? main_diagonal : main_diagonal - lower_diagonal * upper_previous);
    upper_previous = upper_diagonal * pivot_inv;
    lowers[i] = lower_diagonal;
    uppers[i] = upper_previous;
    pivots_inv[i] = pivot_inv;
  }
}

inline void tdma_x(
    const uint32_t nx,
    const uint32_t ny,
    device const float * const lowers,
    device const float * const uppers,
    device const float * const pivots_inv,
    device float * const inout,
    const uint j
) {
  if (ny <= j) {
    return;
  }
  device float * const inout_j = inout + j * nx;
  float value = inout_j[0] * pivots_inv[0];
  inout_j[0] = value;
  for (uint i = 1; i < nx; i++) {
    value = (inout_j[i] - lowers[i] * value) * pivots_inv[i];
    inout_j[i] = value;
  }
  for (int i = nx - 2; i >= 0; i--) {
    value = inout_j[i] - uppers[i] * value;
    inout_j[i] = value;
  }
}

kernel void solve_implicit_x(
    constant const uint &runge_kutta_step [[buffer(0)]],
    device const float * const factorized_lower_diagonals [[buffer(1)]],
    device const float * const factorized_upper_diagonals [[buffer(2)]],
    device const float * const factorized_pivots_inv [[buffer(3)]],
    device float * const dux [[buffer(4)]],
    device float * const duy [[buffer(5)]],
    device float * const dtemperature [[buffer(6)]],
    uint j [[thread_position_in_grid]]
) {
  const uint offset_ux = (runge_kutta_step * N_FIELDS + 0) * NX;
  const uint offset_uy = (runge_kutta_step * N_FIELDS + 1) * NX;
  const uint offset_temperature = (runge_kutta_step * N_FIELDS + 2) * NX;
  tdma_x(
      NX - 1,
      NY,
      factorized_lower_diagonals + offset_ux,
      factorized_upper_diagonals + offset_ux,
      factorized_pivots_inv + offset_ux,
      dux,
      j
  );
  tdma_x(
      NX,
      NY - 1,
      factorized_lower_diagonals + offset_uy,
      factorized_upper_diagonals + offset_uy,
      factorized_pivots_inv + offset_uy,
      duy,
      j
  );
  tdma_x(
      NX,
      NY,
      factorized_lower_diagonals + offset_temperature,
      factorized_upper_diagonals + offset_temperature,
      factorized_pivots_inv + offset_temperature,
      dtemperature,
      j
  );
}
