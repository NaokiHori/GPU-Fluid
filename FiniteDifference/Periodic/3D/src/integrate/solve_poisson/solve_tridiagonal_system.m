#include "memory.h"
#include "shared_buffer.h"
#include "./solve_tridiagonal_system.h"

int solve_tridiagonal_system_data_initialize(
    id<MTLDevice> device,
    const domain_t * const domain,
    solve_tridiagonal_system_data_t * const solve_tridiagonal_system_data
) {
  const size_t nx = domain->x_coordinate.nitems;
  const size_t ny = domain->y_coordinate.nitems;
  const size_t nz = domain->z_coordinate.nitems;
  if (0 != compute_pipeline_initialize(
      device,
      "src/integrate/solve_poisson/solve_tridiagonal_system.metal",
      "solve_tridiagonal_system",
      @{
        @"NX": @(nx),
        @"NY": @(ny),
        @"NZ": @(nz),
      },
      MTLSizeMake(16, 16, 1),
      &solve_tridiagonal_system_data->compute_pipeline
  )) {
    return 1;
  }
  id<MTLBuffer> * const mtl_buffer_lower_diagonals = &solve_tridiagonal_system_data->mtl_buffer_lower_diagonals;
  id<MTLBuffer> * const mtl_buffer_upper_diagonals = &solve_tridiagonal_system_data->mtl_buffer_upper_diagonals;
  *mtl_buffer_lower_diagonals = create_shared_buffer_or_die(device, nz * sizeof(float));
  *mtl_buffer_upper_diagonals = create_shared_buffer_or_die(device, nz * sizeof(float));
  float * const ptr_mtl_buffer_lower_diagonals = [*mtl_buffer_lower_diagonals contents];
  float * const ptr_mtl_buffer_upper_diagonals = [*mtl_buffer_upper_diagonals contents];
  double ** const lower_diagonals = &solve_tridiagonal_system_data->lower_diagonals;
  double ** const upper_diagonals = &solve_tridiagonal_system_data->upper_diagonals;
  *lower_diagonals = memory_alloc(nz, sizeof(double));
  *upper_diagonals = memory_alloc(nz, sizeof(double));
  for (size_t k = 1; k <= nz; k++) {
    double * const lower_diagonal = *lower_diagonals + k - 1;
    double * const upper_diagonal = *upper_diagonals + k - 1;
    // impose neumann
    if (1 == k) {
      *lower_diagonal = 0.;
    } else {
      *lower_diagonal = domain->z_coordinate.center_laplace_operators.lower_diagonals[k];
    }
    if (nz == k) {
      *upper_diagonal = 0.;
    } else {
      *upper_diagonal = domain->z_coordinate.center_laplace_operators.upper_diagonals[k];
    }
    ptr_mtl_buffer_lower_diagonals[k - 1] = *lower_diagonal;
    ptr_mtl_buffer_upper_diagonals[k - 1] = *upper_diagonal;
  }
  return 0;
}

int solve_tridiagonal_system(
    const domain_t * const domain,
    solve_tridiagonal_system_data_t * const solve_tridiagonal_system_data,
    MPSCommandBuffer * const command_buffer,
    id<MTLBuffer> mtl_buffer_inverse_values,
    id<MTLBuffer> mtl_buffer_values
) {
  const size_t nx = domain->x_coordinate.nitems;
  const size_t ny = domain->y_coordinate.nitems;
  const size_t nxh = nx / 2 + 1;
  id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
  [encoder setComputePipelineState:solve_tridiagonal_system_data->compute_pipeline.pipeline_state];
  [encoder setBuffer:solve_tridiagonal_system_data->mtl_buffer_lower_diagonals offset:0 atIndex:0];
  [encoder setBuffer:solve_tridiagonal_system_data->mtl_buffer_upper_diagonals offset:0 atIndex:1];
  [encoder setBuffer:mtl_buffer_inverse_values offset:0 atIndex:2];
  [encoder setBuffer:mtl_buffer_values offset:0 atIndex:3];
  //
  MTLSize grid_size = MTLSizeMake(nxh, ny, 1);
  [encoder dispatchThreads:grid_size threadsPerThreadgroup:solve_tridiagonal_system_data->compute_pipeline.threadgroup_size];
  [encoder endEncoding];
  return 0;
}

