#include "shared_buffer.h"
#include "./update_field.h"

int update_field_data_initialize(
    id<MTLDevice> device,
    const domain_t * const domain,
    update_field_data_t * const update_field_data
) {
  if (0 != solve_implicit_z_data_initialize(
      device,
      domain,
      &update_field_data->solve_implicit_z_data
  )) {
    return 1;
  }
  if (0 != update_data_initialize(
      device,
      domain,
      &update_field_data->update_data
  )) {
    return 1;
  }
  return 0;
}

int update_field_prepare(
    update_field_data_t * const update_field_data,
    id<MTLComputeCommandEncoder> encoder,
    id<MTLBuffer> mtl_buffer_dt,
    const float diffusivity
) {
  const float diffusivities[N_FIELDS] = {diffusivity, diffusivity, diffusivity, diffusivity};
  float off_diagonal_prefactors[N_RUNGE_KUTTA_STEPS * N_FIELDS];
  for (size_t step = 0; step < N_RUNGE_KUTTA_STEPS; step++) {
    for (size_t field = 0; field < N_FIELDS; field++) {
      off_diagonal_prefactors[step * N_FIELDS + field] =
        - 0.5f * diffusivities[field] * runge_kutta_coefficients[step].implicit;
    }
  }
  return solve_implicit_z_factorize(
      &update_field_data->solve_implicit_z_data,
      encoder,
      mtl_buffer_dt,
      off_diagonal_prefactors
  );
}

int update_field(
    const domain_t * const domain,
    update_field_data_t * const update_field_data,
    id<MTLComputeCommandEncoder> encoder,
    const size_t runge_kutta_step,
    flow_field_t * const flow_field,
    flow_solver_t * const flow_solver
) {
  solve_implicit_z(
      domain,
      &update_field_data->solve_implicit_z_data,
      encoder,
      runge_kutta_step,
      flow_solver
  );
  update(
      domain,
      &update_field_data->update_data,
      encoder,
      flow_field,
      flow_solver
  );
  return 0;
}
