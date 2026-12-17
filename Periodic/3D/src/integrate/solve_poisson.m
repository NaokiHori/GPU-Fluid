#include <complex.h>
#include "memory.h"
#include "shared_buffer.h"
#include "./solve_poisson.h"

int solve_poisson_data_initialize(
    id<MTLDevice> device,
    const domain_t * const domain,
    id<MTLBuffer> buffer,
    solve_poisson_data_t * const solve_poisson_data
) {
  const size_t nx = domain->x_coordinate.nitems;
  const size_t ny = domain->y_coordinate.nitems;
  const size_t nz = domain->z_coordinate.nitems;
  const size_t nxh = nx / 2 + 1;
  MPSGraph ** const graph = &solve_poisson_data->graph;
  *graph = [MPSGraph new];
  solve_poisson_data->auxiliary = create_shared_buffer_or_die(
      device,
      nxh * ny * nz * sizeof(float complex)
  );
  if (0 != compute_right_hand_side_initialize(
      device,
      domain,
      &solve_poisson_data->compute_right_hand_side_data
  )) {
    return 1;
  }
  if (0 != transform_data_initialize(
      *graph,
      domain,
      buffer,
      solve_poisson_data->auxiliary,
      &solve_poisson_data->transform_data
  )) {
    return 1;
  }
  if (0 != solve_tridiagonal_system_data_initialize(
      device,
      domain,
      &solve_poisson_data->solve_tridiagonal_system_data
  )) {
    return 1;
  }
  // pre-compute quantities used by the kernel tridiagonal solver
  id<MTLBuffer> * const inverse_values = &solve_poisson_data->inverse_values;
  *inverse_values = create_shared_buffer_or_die(
      device,
      nxh * ny * nz * sizeof(float)
  );
  float * const ptr_inverse_values = [*inverse_values contents];
  const double * const x_eigenvalues = solve_poisson_data->transform_data.x_eigenvalues;
  const double * const y_eigenvalues = solve_poisson_data->transform_data.y_eigenvalues;
  const double * const lower_diagonals = solve_poisson_data->solve_tridiagonal_system_data.lower_diagonals;
  const double * const upper_diagonals = solve_poisson_data->solve_tridiagonal_system_data.upper_diagonals;
  for (size_t j = 0; j < ny; j++) {
    const double y_eigenvalue = y_eigenvalues[j];
    for (size_t i = 0; i < nxh; i++) {
      const double x_eigenvalue = x_eigenvalues[i];
      // eigenvalues are non-positive, while lower/upper diagonals are positive
      const double eigenvalue_negative = - x_eigenvalue - y_eigenvalue;
      double r = eigenvalue_negative + lower_diagonals[0];
      ptr_inverse_values[(0 * ny + j) * nxh + i] = - 1. / (upper_diagonals[0] + r);
      for (size_t k = 1; k < nz; k++) {
        r = eigenvalue_negative + lower_diagonals[k] * (r / (upper_diagonals[k - 1] + r));
        ptr_inverse_values[(k * ny + j) * nxh + i] = 0 == i && 0 == j && nz - 1 == k
          ? 0.
          : - 1. / (upper_diagonals[k] + r);
      }
    }
  }
  return 0;
}

int solve_poisson(
    const domain_t * const domain,
    solve_poisson_data_t * const solve_poisson_data,
    MPSCommandBuffer * const command_buffer,
    const runge_kutta_coefficient_t * const runge_kutta_coefficient,
    id<MTLBuffer> mtl_buffer_dt,
    flow_field_t * const flow_field,
    flow_solver_t * const flow_solver
) {
  if (0 != compute_right_hand_side(
      domain,
      &solve_poisson_data->compute_right_hand_side_data,
      command_buffer,
      runge_kutta_coefficient->implicit,
      mtl_buffer_dt,
      flow_field->ux,
      flow_field->uy,
      flow_field->uz,
      flow_solver->scalar_potential // use scalar_potential to store divergence
  )) {
    return 1;
  }
  if (0 != transform(
      solve_poisson_data->graph,
      &solve_poisson_data->transform_data,
      command_buffer,
      true
  )) {
    return 1;
  }
  if (0 != solve_tridiagonal_system(
      domain,
      &solve_poisson_data->solve_tridiagonal_system_data,
      command_buffer,
      solve_poisson_data->inverse_values,
      solve_poisson_data->auxiliary
  )) {
    return 1;
  }
  if (0 != transform(
      solve_poisson_data->graph,
      &solve_poisson_data->transform_data,
      command_buffer,
      false
  )) {
    return 1;
  }
  return 0;
}

