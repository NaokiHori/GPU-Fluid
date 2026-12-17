#include <metal_stdlib>

using namespace metal;

kernel void factorize_implicit_y(
    constant const float * const off_diagonal_prefactors [[buffer(0)]],
    device const float * const dt [[buffer(1)]],
    // [ux: 0, uy: 1, temperature: 2][NY], uy only uses the first NY - 1 items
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
  // uy is defined on cell faces, whose wall-normal size is smaller by one
  const uint ny = 1 == field ? NY - 1 : NY;
  const float off_diagonal_prefactor = off_diagonal_prefactors[n] * *dt;
  device const float * const field_lower_diagonals = lower_diagonals + field * NY;
  device const float * const field_upper_diagonals = upper_diagonals + field * NY;
  device float * const lowers = factorized_lower_diagonals + n * NY;
  device float * const uppers = factorized_upper_diagonals + n * NY;
  device float * const pivots_inv = factorized_pivots_inv + n * NY;
  float upper_previous = 0.f;
  for (uint j = 0; j < ny; j++) {
    const float lower_diagonal = off_diagonal_prefactor * field_lower_diagonals[j]; // NOTE: to impose BC at j = 0
    const float upper_diagonal = off_diagonal_prefactor * field_upper_diagonals[j]; // NOTE: to impose BC at j = ny - 1
    const float main_diagonal = 1.f - lower_diagonal - upper_diagonal;
    // NOTE: assuming full rank matrix
    const float pivot_inv = 1.f / (0 == j ? main_diagonal : main_diagonal - lower_diagonal * upper_previous);
    upper_previous = upper_diagonal * pivot_inv;
    lowers[j] = lower_diagonal;
    uppers[j] = upper_previous;
    pivots_inv[j] = pivot_inv;
  }
}

inline void tdma_y(
    const uint32_t nx,
    const uint32_t ny,
    device const float * const lowers,
    device const float * const uppers,
    device const float * const pivots_inv,
    device float * const inout,
    uint i
) {
  if (nx <= i) {
    return;
  }
#define INOUT(j) inout[(j) * nx + (i)]
  float value = INOUT(0) * pivots_inv[0];
  INOUT(0) = value;
  for (uint j = 1; j < ny; j++) {
    value = (INOUT(j) - lowers[j] * value) * pivots_inv[j];
    INOUT(j) = value;
  }
  for (int j = ny - 2; j >= 0; j--) {
    value = INOUT(j) - uppers[j] * value;
    INOUT(j) = value;
  }
#undef INOUT
}

kernel void solve_implicit_y(
    constant const uint &runge_kutta_step [[buffer(0)]],
    device const float * const factorized_lower_diagonals [[buffer(1)]],
    device const float * const factorized_upper_diagonals [[buffer(2)]],
    device const float * const factorized_pivots_inv [[buffer(3)]],
    device float * const dux [[buffer(4)]],
    device float * const duy [[buffer(5)]],
    device float * const dtemperature [[buffer(6)]],
    uint i [[thread_position_in_grid]]
) {
  const uint offset_ux = (runge_kutta_step * N_FIELDS + 0) * NY;
  const uint offset_uy = (runge_kutta_step * N_FIELDS + 1) * NY;
  const uint offset_temperature = (runge_kutta_step * N_FIELDS + 2) * NY;
  tdma_y(
      NX - 1,
      NY,
      factorized_lower_diagonals + offset_ux,
      factorized_upper_diagonals + offset_ux,
      factorized_pivots_inv + offset_ux,
      dux,
      i
  );
  tdma_y(
      NX,
      NY - 1,
      factorized_lower_diagonals + offset_uy,
      factorized_upper_diagonals + offset_uy,
      factorized_pivots_inv + offset_uy,
      duy,
      i
  );
  tdma_y(
      NX,
      NY,
      factorized_lower_diagonals + offset_temperature,
      factorized_upper_diagonals + offset_temperature,
      factorized_pivots_inv + offset_temperature,
      dtemperature,
      i
  );
}
