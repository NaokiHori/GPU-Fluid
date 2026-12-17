#include "shared_buffer.h"
#include "./solve_implicit_z.h"

int solve_implicit_z_data_initialize(
    id<MTLDevice> device,
    const domain_t * const domain,
    solve_implicit_z_data_t * const solve_implicit_z_data
) {
  const size_t nx = domain->x_coordinate.nitems;
  const size_t ny = domain->y_coordinate.nitems;
  const size_t nz = domain->z_coordinate.nitems;
  NSDictionary * const macros = @{
    @"NX": @(nx),
    @"NY": @(ny),
    @"NZ": @(nz),
    @"N_FIELDS": @(N_FIELDS),
    @"N_RUNGE_KUTTA_STEPS": @(N_RUNGE_KUTTA_STEPS),
  };
  if (0 != compute_pipeline_initialize(
      device,
      "src/integrate/predict_field/update_field/solve_implicit_z.metal",
      "factorize_implicit_z",
      macros,
      MTLSizeMake(32, 1, 1),
      &solve_implicit_z_data->factorize_compute_pipeline
  )) {
    return 1;
  }
  if (0 != compute_pipeline_initialize(
      device,
      "src/integrate/predict_field/update_field/solve_implicit_z.metal",
      "solve_implicit_z",
      macros,
      MTLSizeMake(16, 16, 1),
      &solve_implicit_z_data->solve_compute_pipeline
  )) {
    return 1;
  }
  const size_t nitems_factorized = N_RUNGE_KUTTA_STEPS * N_FIELDS * nz;
  solve_implicit_z_data->factorized_lower_diagonals = create_shared_buffer_or_die(device, nitems_factorized * sizeof(float));
  solve_implicit_z_data->factorized_upper_diagonals = create_shared_buffer_or_die(device, nitems_factorized * sizeof(float));
  solve_implicit_z_data->factorized_pivots_inv = create_shared_buffer_or_die(device, nitems_factorized * sizeof(float));
  // layout: [field (ux, uy, uz, temperature)][nz], where uz only uses the first nz - 1 items
  solve_implicit_z_data->lower_diagonals = create_shared_buffer_or_die(device, N_FIELDS * nz * sizeof(float));
  solve_implicit_z_data->upper_diagonals = create_shared_buffer_or_die(device, N_FIELDS * nz * sizeof(float));
  float * const ptr_lower_diagonals = [solve_implicit_z_data->lower_diagonals contents];
  float * const ptr_upper_diagonals = [solve_implicit_z_data->upper_diagonals contents];
  const tridiagonal_t * const center_laplace_operators = &domain->z_coordinate.center_laplace_operators;
  const tridiagonal_t * const face_laplace_operators = &domain->z_coordinate.face_laplace_operators;
  // dirichlet
  for (size_t k = 1; k <= nz; k++) {
    ptr_lower_diagonals[0 * nz + k - 1] = center_laplace_operators->lower_diagonals[k];
    ptr_upper_diagonals[0 * nz + k - 1] = center_laplace_operators->upper_diagonals[k];
  }
  // dirichlet
  for (size_t k = 1; k <= nz; k++) {
    ptr_lower_diagonals[1 * nz + k - 1] = center_laplace_operators->lower_diagonals[k];
    ptr_upper_diagonals[1 * nz + k - 1] = center_laplace_operators->upper_diagonals[k];
  }
  // dirichlet
  for (size_t k = 2; k <= nz; k++) {
    ptr_lower_diagonals[2 * nz + k - 2] = face_laplace_operators->lower_diagonals[k];
    ptr_upper_diagonals[2 * nz + k - 2] = face_laplace_operators->upper_diagonals[k];
  }
  // dirichlet
  for (size_t k = 1; k <= nz; k++) {
    ptr_lower_diagonals[3 * nz + k - 1] = center_laplace_operators->lower_diagonals[k];
    ptr_upper_diagonals[3 * nz + k - 1] = center_laplace_operators->upper_diagonals[k];
  }
  return 0;
}

int solve_implicit_z_factorize(
    solve_implicit_z_data_t * const solve_implicit_z_data,
    id<MTLComputeCommandEncoder> encoder,
    id<MTLBuffer> mtl_buffer_dt,
    const float off_diagonal_prefactors[N_RUNGE_KUTTA_STEPS * N_FIELDS]
) {
  [encoder setComputePipelineState:solve_implicit_z_data->factorize_compute_pipeline.pipeline_state];
  [encoder setBytes:off_diagonal_prefactors length:N_RUNGE_KUTTA_STEPS * N_FIELDS * sizeof(float) atIndex:0];
  [encoder setBuffer:mtl_buffer_dt offset:0 atIndex:1];
  [encoder setBuffer:solve_implicit_z_data->lower_diagonals offset:0 atIndex:2];
  [encoder setBuffer:solve_implicit_z_data->upper_diagonals offset:0 atIndex:3];
  [encoder setBuffer:solve_implicit_z_data->factorized_lower_diagonals offset:0 atIndex:4];
  [encoder setBuffer:solve_implicit_z_data->factorized_upper_diagonals offset:0 atIndex:5];
  [encoder setBuffer:solve_implicit_z_data->factorized_pivots_inv offset:0 atIndex:6];
  MTLSize grid_size = MTLSizeMake(N_RUNGE_KUTTA_STEPS * N_FIELDS, 1, 1);
  [encoder dispatchThreads:grid_size threadsPerThreadgroup:solve_implicit_z_data->factorize_compute_pipeline.threadgroup_size];
  return 0;
}

int solve_implicit_z(
    const domain_t * const domain,
    solve_implicit_z_data_t * const solve_implicit_z_data,
    id<MTLComputeCommandEncoder> encoder,
    const size_t runge_kutta_step,
    flow_solver_t * const flow_solver
) {
  const NSUInteger nx = domain->x_coordinate.nitems;
  const NSUInteger ny = domain->y_coordinate.nitems;
  const uint32_t step = (uint32_t)runge_kutta_step;
  [encoder setComputePipelineState:solve_implicit_z_data->solve_compute_pipeline.pipeline_state];
  [encoder setBytes:&step length:sizeof(uint32_t) atIndex:0];
  [encoder setBuffer:solve_implicit_z_data->factorized_lower_diagonals offset:0 atIndex:1];
  [encoder setBuffer:solve_implicit_z_data->factorized_upper_diagonals offset:0 atIndex:2];
  [encoder setBuffer:solve_implicit_z_data->factorized_pivots_inv offset:0 atIndex:3];
  [encoder setBuffer:flow_solver->dux offset:0 atIndex:4];
  [encoder setBuffer:flow_solver->duy offset:0 atIndex:5];
  [encoder setBuffer:flow_solver->duz offset:0 atIndex:6];
  [encoder setBuffer:flow_solver->dtemperature offset:0 atIndex:7];
  MTLSize grid_size = MTLSizeMake(nx, ny, 1);
  [encoder dispatchThreads:grid_size threadsPerThreadgroup:solve_implicit_z_data->solve_compute_pipeline.threadgroup_size];
  return 0;
}
