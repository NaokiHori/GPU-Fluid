#include "shared_buffer.h"
#include "./solve_implicit_y.h"

int solve_implicit_y_data_initialize(
    id<MTLDevice> device,
    const domain_t * const domain,
    solve_implicit_y_data_t * const solve_implicit_y_data
) {
  const size_t nx = domain->x_coordinate.nitems;
  const size_t ny = domain->y_coordinate.nitems;
  NSDictionary * const macros = @{
    @"NX": @(nx),
    @"NY": @(ny),
    @"N_FIELDS": @(N_FIELDS),
    @"N_RUNGE_KUTTA_STEPS": @(N_RUNGE_KUTTA_STEPS),
  };
  if (0 != compute_pipeline_initialize(
      device,
      "src/integrate/predict_field/update_field/solve_implicit_y.metal",
      "factorize_implicit_y",
      macros,
      MTLSizeMake(32, 1, 1),
      &solve_implicit_y_data->factorize_compute_pipeline
  )) {
    return 1;
  }
  if (0 != compute_pipeline_initialize(
      device,
      "src/integrate/predict_field/update_field/solve_implicit_y.metal",
      "solve_implicit_y",
      macros,
      MTLSizeMake(128, 1, 1),
      &solve_implicit_y_data->solve_compute_pipeline
  )) {
    return 1;
  }
  const size_t nitems_factorized = N_RUNGE_KUTTA_STEPS * N_FIELDS * ny;
  solve_implicit_y_data->factorized_lower_diagonals = create_shared_buffer_or_die(device, nitems_factorized * sizeof(float));
  solve_implicit_y_data->factorized_upper_diagonals = create_shared_buffer_or_die(device, nitems_factorized * sizeof(float));
  solve_implicit_y_data->factorized_pivots_inv = create_shared_buffer_or_die(device, nitems_factorized * sizeof(float));
  // layout: [field (ux, uy, temperature)][ny], where uy only uses the first ny - 1 items
  solve_implicit_y_data->lower_diagonals = create_shared_buffer_or_die(device, N_FIELDS * ny * sizeof(float));
  solve_implicit_y_data->upper_diagonals = create_shared_buffer_or_die(device, N_FIELDS * ny * sizeof(float));
  float * const ptr_lower_diagonals = [solve_implicit_y_data->lower_diagonals contents];
  float * const ptr_upper_diagonals = [solve_implicit_y_data->upper_diagonals contents];
  const tridiagonal_t * const center_laplace_operators = &domain->y_coordinate.center_laplace_operators;
  const tridiagonal_t * const face_laplace_operators = &domain->y_coordinate.face_laplace_operators;
  // dirichlet
  for (size_t j = 1; j <= ny; j++) {
    ptr_lower_diagonals[0 * ny + j - 1] = center_laplace_operators->lower_diagonals[j];
    ptr_upper_diagonals[0 * ny + j - 1] = center_laplace_operators->upper_diagonals[j];
  }
  // dirichlet
  for (size_t j = 2; j <= ny; j++) {
    ptr_lower_diagonals[1 * ny + j - 2] = face_laplace_operators->lower_diagonals[j];
    ptr_upper_diagonals[1 * ny + j - 2] = face_laplace_operators->upper_diagonals[j];
  }
  // dirichlet
  for (size_t j = 1; j <= ny; j++) {
    ptr_lower_diagonals[2 * ny + j - 1] = center_laplace_operators->lower_diagonals[j];
    ptr_upper_diagonals[2 * ny + j - 1] = center_laplace_operators->upper_diagonals[j];
  }
  return 0;
}

int solve_implicit_y_factorize(
    solve_implicit_y_data_t * const solve_implicit_y_data,
    id<MTLComputeCommandEncoder> encoder,
    id<MTLBuffer> mtl_buffer_dt,
    const float off_diagonal_prefactors[N_RUNGE_KUTTA_STEPS * N_FIELDS]
) {
  [encoder setComputePipelineState:solve_implicit_y_data->factorize_compute_pipeline.pipeline_state];
  [encoder setBytes:off_diagonal_prefactors length:N_RUNGE_KUTTA_STEPS * N_FIELDS * sizeof(float) atIndex:0];
  [encoder setBuffer:mtl_buffer_dt offset:0 atIndex:1];
  [encoder setBuffer:solve_implicit_y_data->lower_diagonals offset:0 atIndex:2];
  [encoder setBuffer:solve_implicit_y_data->upper_diagonals offset:0 atIndex:3];
  [encoder setBuffer:solve_implicit_y_data->factorized_lower_diagonals offset:0 atIndex:4];
  [encoder setBuffer:solve_implicit_y_data->factorized_upper_diagonals offset:0 atIndex:5];
  [encoder setBuffer:solve_implicit_y_data->factorized_pivots_inv offset:0 atIndex:6];
  MTLSize grid_size = MTLSizeMake(N_RUNGE_KUTTA_STEPS * N_FIELDS, 1, 1);
  [encoder dispatchThreads:grid_size threadsPerThreadgroup:solve_implicit_y_data->factorize_compute_pipeline.threadgroup_size];
  return 0;
}

int solve_implicit_y(
    const domain_t * const domain,
    solve_implicit_y_data_t * const solve_implicit_y_data,
    id<MTLComputeCommandEncoder> encoder,
    const size_t runge_kutta_step,
    flow_solver_t * const flow_solver
) {
  const NSUInteger nx = domain->x_coordinate.nitems;
  const uint32_t step = (uint32_t)runge_kutta_step;
  [encoder setComputePipelineState:solve_implicit_y_data->solve_compute_pipeline.pipeline_state];
  [encoder setBytes:&step length:sizeof(uint32_t) atIndex:0];
  [encoder setBuffer:solve_implicit_y_data->factorized_lower_diagonals offset:0 atIndex:1];
  [encoder setBuffer:solve_implicit_y_data->factorized_upper_diagonals offset:0 atIndex:2];
  [encoder setBuffer:solve_implicit_y_data->factorized_pivots_inv offset:0 atIndex:3];
  [encoder setBuffer:flow_solver->dux offset:0 atIndex:4];
  [encoder setBuffer:flow_solver->duy offset:0 atIndex:5];
  [encoder setBuffer:flow_solver->dtemperature offset:0 atIndex:6];
  MTLSize grid_size = MTLSizeMake(nx, 1, 1);
  [encoder dispatchThreads:grid_size threadsPerThreadgroup:solve_implicit_y_data->solve_compute_pipeline.threadgroup_size];
  return 0;
}

