#include <metal_stdlib>

using namespace metal;

kernel void factorize_implicit_z(
    constant const float * const off_diagonal_prefactors [[buffer(0)]],
    device const float * const dt [[buffer(1)]],
    // [ux: 0, uy: 1, uz: 2, temperature: 3][NZ], uz only uses the first NZ - 1 items
    device const float * const lower_diagonals [[buffer(2)]],
    device const float * const upper_diagonals [[buffer(3)]],
    device float * const factorized_lower_diagonals [[buffer(4)]],
    device float * const factorized_upper_diagonals [[buffer(5)]],
    device float * const factorized_pivots_inv [[buffer(6)]],
    // [runge_kutta_step][ux: 0, uy: 1, uz: 2, temperature: 3]
    uint n [[thread_position_in_grid]]
) {
  if (N_RUNGE_KUTTA_STEPS * N_FIELDS <= n) {
    return;
  }
  const uint field = n % N_FIELDS;
  // uz is defined on cell faces, whose wall-normal size is smaller by one
  const uint nz = 2 == field ? NZ - 1 : NZ;
  const float off_diagonal_prefactor = off_diagonal_prefactors[n] * *dt;
  device const float * const field_lower_diagonals = lower_diagonals + field * NZ;
  device const float * const field_upper_diagonals = upper_diagonals + field * NZ;
  device float * const lowers = factorized_lower_diagonals + n * NZ;
  device float * const uppers = factorized_upper_diagonals + n * NZ;
  device float * const pivots_inv = factorized_pivots_inv + n * NZ;
  float upper_previous = 0.f;
  for (uint k = 0; k < nz; k++) {
    const float lower_diagonal = off_diagonal_prefactor * field_lower_diagonals[k]; // NOTE: to impose BC at k = 0
    const float upper_diagonal = off_diagonal_prefactor * field_upper_diagonals[k]; // NOTE: to impose BC at k = nz - 1
    const float main_diagonal = 1.f - lower_diagonal - upper_diagonal;
    // NOTE: assuming full rank matrix
    const float pivot_inv = 1.f / (0 == k ? main_diagonal : main_diagonal - lower_diagonal * upper_previous);
    upper_previous = upper_diagonal * pivot_inv;
    lowers[k] = lower_diagonal;
    uppers[k] = upper_previous;
    pivots_inv[k] = pivot_inv;
  }
}

inline void tdma_z(
    const uint32_t nx,
    const uint32_t ny,
    const uint32_t nz,
    device const float * const lowers,
    device const float * const uppers,
    device const float * const pivots_inv,
    device float * const inout,
    uint2 id
) {
  const uint32_t i = id.x;
  const uint32_t j = id.y;
  if (nx <= i || ny <= j) {
    return;
  }
#define INOUT(k) inout[((k) * ny + (j)) * nx + i]
  float value = INOUT(0) * pivots_inv[0];
  INOUT(0) = value;
  for (uint k = 1; k < nz; k++) {
    value = (INOUT(k) - lowers[k] * value) * pivots_inv[k];
    INOUT(k) = value;
  }
  for (int k = nz - 2; k >= 0; k--) {
    value = INOUT(k) - uppers[k] * value;
    INOUT(k) = value;
  }
#undef INOUT
}

kernel void solve_implicit_z(
    constant const uint &runge_kutta_step [[buffer(0)]],
    device const float * const factorized_lower_diagonals [[buffer(1)]],
    device const float * const factorized_upper_diagonals [[buffer(2)]],
    device const float * const factorized_pivots_inv [[buffer(3)]],
    device float * const dux [[buffer(4)]],
    device float * const duy [[buffer(5)]],
    device float * const duz [[buffer(6)]],
    device float * const dtemperature [[buffer(7)]],
    uint2 id [[thread_position_in_grid]]
) {
  const uint offset_ux = (runge_kutta_step * N_FIELDS + 0) * NZ;
  const uint offset_uy = (runge_kutta_step * N_FIELDS + 1) * NZ;
  const uint offset_uz = (runge_kutta_step * N_FIELDS + 2) * NZ;
  const uint offset_temperature = (runge_kutta_step * N_FIELDS + 3) * NZ;
  tdma_z(
      NX,
      NY,
      NZ,
      factorized_lower_diagonals + offset_ux,
      factorized_upper_diagonals + offset_ux,
      factorized_pivots_inv + offset_ux,
      dux,
      id
  );
  tdma_z(
      NX,
      NY,
      NZ,
      factorized_lower_diagonals + offset_uy,
      factorized_upper_diagonals + offset_uy,
      factorized_pivots_inv + offset_uy,
      duy,
      id
  );
  tdma_z(
      NX,
      NY,
      NZ - 1,
      factorized_lower_diagonals + offset_uz,
      factorized_upper_diagonals + offset_uz,
      factorized_pivots_inv + offset_uz,
      duz,
      id
  );
  tdma_z(
      NX,
      NY,
      NZ,
      factorized_lower_diagonals + offset_temperature,
      factorized_upper_diagonals + offset_temperature,
      factorized_pivots_inv + offset_temperature,
      dtemperature,
      id
  );
}
