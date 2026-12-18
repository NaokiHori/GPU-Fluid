#include "shared_buffer.h"
#include "./solve_implicit_x.h"

int solve_implicit_x_data_initialize(
    id<MTLDevice> device,
    const domain_t * const domain,
    solve_implicit_x_data_t * const solve_implicit_x_data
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
      "src/integrate/predict_field/update_field/solve_implicit_x.metal",
      "factorize_implicit_x",
      macros,
      MTLSizeMake(32, 1, 1),
      &solve_implicit_x_data->factorize_compute_pipeline
  )) {
    return 1;
  }
  if (0 != compute_pipeline_initialize(
      device,
      "src/integrate/predict_field/update_field/solve_implicit_x.metal",
      "solve_implicit_x",
      macros,
      MTLSizeMake(128, 1, 1),
      &solve_implicit_x_data->solve_compute_pipeline
  )) {
    return 1;
  }
  const size_t nitems_factorized = N_RUNGE_KUTTA_STEPS * N_FIELDS * nx;
  solve_implicit_x_data->factorized_lower_diagonals = create_shared_buffer_or_die(device, nitems_factorized * sizeof(float));
  solve_implicit_x_data->factorized_upper_diagonals = create_shared_buffer_or_die(device, nitems_factorized * sizeof(float));
  solve_implicit_x_data->factorized_pivots_inv = create_shared_buffer_or_die(device, nitems_factorized * sizeof(float));
  // layout: [field (ux, uy, temperature)][nx], where ux only uses the first nx - 1 items
  solve_implicit_x_data->lower_diagonals = create_shared_buffer_or_die(device, N_FIELDS * nx * sizeof(float));
  solve_implicit_x_data->upper_diagonals = create_shared_buffer_or_die(device, N_FIELDS * nx * sizeof(float));
  float * const ptr_lower_diagonals = [solve_implicit_x_data->lower_diagonals contents];
  float * const ptr_upper_diagonals = [solve_implicit_x_data->upper_diagonals contents];
  const tridiagonal_t * const center_laplace_operators = &domain->x_coordinate.center_laplace_operators;
  const tridiagonal_t * const face_laplace_operators = &domain->x_coordinate.face_laplace_operators;
  // dirichlet
  for (size_t i = 2; i <= nx; i++) {
    ptr_lower_diagonals[0 * nx + i - 2] = face_laplace_operators->lower_diagonals[i];
    ptr_upper_diagonals[0 * nx + i - 2] = face_laplace_operators->upper_diagonals[i];
  }
  // dirichlet
  for (size_t i = 1; i <= nx; i++) {
    ptr_lower_diagonals[1 * nx + i - 1] = center_laplace_operators->lower_diagonals[i];
    ptr_upper_diagonals[1 * nx + i - 1] = center_laplace_operators->upper_diagonals[i];
  }
  // neumann
  for (size_t i = 1; i <= nx; i++) {
    ptr_lower_diagonals[2 * nx + i - 1] = 1 == i ? 0. : center_laplace_operators->lower_diagonals[i];
    ptr_upper_diagonals[2 * nx + i - 1] = nx == i ? 0. : center_laplace_operators->upper_diagonals[i];
  }
  return 0;
}

int solve_implicit_x_factorize(
    solve_implicit_x_data_t * const solve_implicit_x_data,
    id<MTLComputeCommandEncoder> encoder,
    id<MTLBuffer> mtl_buffer_dt,
    const float off_diagonal_prefactors[N_RUNGE_KUTTA_STEPS * N_FIELDS]
) {
  [encoder setComputePipelineState:solve_implicit_x_data->factorize_compute_pipeline.pipeline_state];
  [encoder setBytes:off_diagonal_prefactors length:N_RUNGE_KUTTA_STEPS * N_FIELDS * sizeof(float) atIndex:0];
  [encoder setBuffer:mtl_buffer_dt offset:0 atIndex:1];
  [encoder setBuffer:solve_implicit_x_data->lower_diagonals offset:0 atIndex:2];
  [encoder setBuffer:solve_implicit_x_data->upper_diagonals offset:0 atIndex:3];
  [encoder setBuffer:solve_implicit_x_data->factorized_lower_diagonals offset:0 atIndex:4];
  [encoder setBuffer:solve_implicit_x_data->factorized_upper_diagonals offset:0 atIndex:5];
  [encoder setBuffer:solve_implicit_x_data->factorized_pivots_inv offset:0 atIndex:6];
  MTLSize grid_size = MTLSizeMake(N_RUNGE_KUTTA_STEPS * N_FIELDS, 1, 1);
  [encoder dispatchThreads:grid_size threadsPerThreadgroup:solve_implicit_x_data->factorize_compute_pipeline.threadgroup_size];
  return 0;
}

int solve_implicit_x(
    const domain_t * const domain,
    solve_implicit_x_data_t * const solve_implicit_x_data,
    id<MTLComputeCommandEncoder> encoder,
    const size_t runge_kutta_step,
    flow_solver_t * const flow_solver
) {
  const NSUInteger ny = domain->y_coordinate.nitems;
  const uint32_t step = (uint32_t)runge_kutta_step;
  [encoder setComputePipelineState:solve_implicit_x_data->solve_compute_pipeline.pipeline_state];
  [encoder setBytes:&step length:sizeof(uint32_t) atIndex:0];
  [encoder setBuffer:solve_implicit_x_data->factorized_lower_diagonals offset:0 atIndex:1];
  [encoder setBuffer:solve_implicit_x_data->factorized_upper_diagonals offset:0 atIndex:2];
  [encoder setBuffer:solve_implicit_x_data->factorized_pivots_inv offset:0 atIndex:3];
  [encoder setBuffer:flow_solver->dux offset:0 atIndex:4];
  [encoder setBuffer:flow_solver->duy offset:0 atIndex:5];
  [encoder setBuffer:flow_solver->dtemperature offset:0 atIndex:6];
  MTLSize grid_size = MTLSizeMake(ny, 1, 1);
  [encoder dispatchThreads:grid_size threadsPerThreadgroup:solve_implicit_x_data->solve_compute_pipeline.threadgroup_size];
  return 0;
}

