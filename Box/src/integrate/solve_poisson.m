#include "memory.h"
#include "shared_buffer.h"
#include "./solve_poisson.h"

int solve_poisson_data_initialize(
    id<MTLDevice> device,
    const domain_t * const domain,
    solve_poisson_data_t * const solve_poisson_data
) {
  const size_t nx = domain->x_coordinate.nitems;
  const size_t ny = domain->y_coordinate.nitems;
  solve_poisson_data->values = create_shared_buffer(
      device,
      domain->x_coordinate.nitems * domain->y_coordinate.nitems * sizeof(float)
  );
  if (0 != compute_right_hand_side_initialize(
      device,
      domain,
      &solve_poisson_data->compute_right_hand_side_data
  )) {
    return 1;
  }
  if (0 != solve_poisson_x_data_initialize(
      device,
      domain,
      &solve_poisson_data->solve_poisson_x_data
  )) {
    return 1;
  }
  if (0 != solve_poisson_y_data_initialize(
      device,
      domain,
      &solve_poisson_data->solve_poisson_y_data
  )) {
    return 1;
  }
  // pre-compute quantities used by the kernel tridiagonal solver
  id<MTLBuffer> * const inverse_values = &solve_poisson_data->inverse_values;
  *inverse_values = create_shared_buffer(
      device,
      nx * ny * sizeof(float)
  );
  float * const ptr_inverse_values = [*inverse_values contents];
  const double * const eigenvalues = solve_poisson_data->solve_poisson_x_data.eigenvalues;
  const double * const lower_diagonals = solve_poisson_data->solve_poisson_y_data.lower_diagonals;
  const double * const upper_diagonals = solve_poisson_data->solve_poisson_y_data.upper_diagonals;
  for (size_t i = 0; i < nx; i++) {
    // eigenvalues are non-positive, while lower/upper diagonals are positive
    const double eigenvalue_negative = - eigenvalues[i];
    double r = eigenvalue_negative + lower_diagonals[0];
    ptr_inverse_values[0 * nx + i] = - 1. / (upper_diagonals[0] + r);
    for (size_t j = 1; j < ny; j++) {
      r = eigenvalue_negative + lower_diagonals[j] * (r / (upper_diagonals[j - 1] + r));
      ptr_inverse_values[j * nx + i] = 0 == i && ny - 1 == j
        ? 0.
        : - 1. / (upper_diagonals[j] + r);
    }
  }
  return 0;
}

int solve_poisson(
    const domain_t * const domain,
    solve_poisson_data_t * const solve_poisson_data,
    id<MTLComputeCommandEncoder> encoder,
    const runge_kutta_coefficient_t * const runge_kutta_coefficient,
    id<MTLBuffer> mtl_buffer_dt,
    flow_field_t * const flow_field,
    flow_solver_t * const flow_solver
) {
  if (0 != compute_right_hand_side(
      domain,
      &solve_poisson_data->compute_right_hand_side_data,
      encoder,
      runge_kutta_coefficient->implicit,
      mtl_buffer_dt,
      flow_field->ux,
      flow_field->uy,
      flow_solver->scalar_potential // use scalar_potential to store divergence
  )) {
    return 1;
  }
  if (0 != solve_poisson_x(
      domain,
      &solve_poisson_data->solve_poisson_x_data,
      encoder,
      solve_poisson_data->solve_poisson_x_data.forward_operator,
      flow_solver->scalar_potential,
      solve_poisson_data->values
  )) {
    return 1;
  }
  if (0 != solve_poisson_y(
      domain,
      &solve_poisson_data->solve_poisson_y_data,
      encoder,
      solve_poisson_data->inverse_values,
      solve_poisson_data->values
  )) {
    return 1;
  }
  if (0 != solve_poisson_x(
      domain,
      &solve_poisson_data->solve_poisson_x_data,
      encoder,
      solve_poisson_data->solve_poisson_x_data.backward_operator,
      solve_poisson_data->values,
      flow_solver->scalar_potential
  )) {
    return 1;
  }
  return 0;
}

