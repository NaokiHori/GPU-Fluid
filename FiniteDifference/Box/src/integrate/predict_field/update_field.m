#include "shared_buffer.h"
#include "./update_field.h"

int update_field_data_initialize(
    id<MTLDevice> device,
    const domain_t * const domain,
    update_field_data_t * const update_field_data
) {
  const size_t nx = domain->x_coordinate.nitems;
  const size_t ny = domain->y_coordinate.nitems;
  if (0 != solve_implicit_x_data_initialize(
      device,
      domain,
      &update_field_data->solve_implicit_x_data
  )) {
    return 1;
  }
  if (0 != solve_implicit_y_data_initialize(
      device,
      domain,
      &update_field_data->solve_implicit_y_data
  )) {
    return 1;
  }
  if (0 != compute_pipeline_initialize(
      device,
      "src/integrate/predict_field/update_field/update.metal",
      "update",
      @{
        @"NX": @(nx),
        @"NY": @(ny),
      },
      MTLSizeMake(16, 16, 1),
      &update_field_data->compute_pipeline_update
  )) {
    return 1;
  }
  return 0;
}

static int update(
    const domain_t * const domain,
    update_field_data_t * const update_field_data,
    id<MTLComputeCommandEncoder> encoder,
    flow_field_t * const flow_field,
    flow_solver_t * const flow_solver
) {
  [encoder setComputePipelineState:update_field_data->compute_pipeline_update.pipeline_state];
  [encoder setBuffer:flow_solver->dux offset:0 atIndex:0];
  [encoder setBuffer:flow_solver->duy offset:0 atIndex:1];
  [encoder setBuffer:flow_solver->dtemperature offset:0 atIndex:2];
  [encoder setBuffer:flow_field->ux offset:0 atIndex:3];
  [encoder setBuffer:flow_field->uy offset:0 atIndex:4];
  [encoder setBuffer:flow_field->temperature offset:0 atIndex:5];
  //
  MTLSize grid_size = MTLSizeMake(domain->x_coordinate.nitems + 2, domain->y_coordinate.nitems + 2, 1);
  [encoder dispatchThreads:grid_size threadsPerThreadgroup:update_field_data->compute_pipeline_update.threadgroup_size];
  return 0;
}

int update_field_prepare(
    update_field_data_t * const update_field_data,
    id<MTLComputeCommandEncoder> encoder,
    id<MTLBuffer> mtl_buffer_dt,
    const float diffusivity
) {
  const float diffusivities[N_FIELDS] = {diffusivity, diffusivity, diffusivity};
  float off_diagonal_prefactors[N_RUNGE_KUTTA_STEPS * N_FIELDS];
  for (size_t step = 0; step < N_RUNGE_KUTTA_STEPS; step++) {
    for (size_t field = 0; field < N_FIELDS; field++) {
      off_diagonal_prefactors[step * N_FIELDS + field] =
        - 0.5f * diffusivities[field] * runge_kutta_coefficients[step].implicit;
    }
  }
  if (0 != solve_implicit_x_factorize(
      &update_field_data->solve_implicit_x_data,
      encoder,
      mtl_buffer_dt,
      off_diagonal_prefactors
  )) {
    return 1;
  }
  if (0 != solve_implicit_y_factorize(
      &update_field_data->solve_implicit_y_data,
      encoder,
      mtl_buffer_dt,
      off_diagonal_prefactors
  )) {
    return 1;
  }
  return 0;
}

int update_field(
    const domain_t * const domain,
    update_field_data_t * const update_field_data,
    id<MTLComputeCommandEncoder> encoder,
    const size_t runge_kutta_step,
    flow_field_t * const flow_field,
    flow_solver_t * const flow_solver
) {
  solve_implicit_x(
      domain,
      &update_field_data->solve_implicit_x_data,
      encoder,
      runge_kutta_step,
      flow_solver
  );
  solve_implicit_y(
      domain,
      &update_field_data->solve_implicit_y_data,
      encoder,
      runge_kutta_step,
      flow_solver
  );
  update(
      domain,
      update_field_data,
      encoder,
      flow_field,
      flow_solver
  );
  return 0;
}

