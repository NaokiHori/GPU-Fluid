#include "memory.h"
#include "shared_buffer.h"
#include "./solve_poisson_x.h"
#include "./solve_poisson_x/eigendecomposition.h"

static int compare_eigen_pairs(
    const void * const a,
    const void * const b
) {
  const eigen_pair_t * const eigen_pair_a = a;
  const eigen_pair_t * const eigen_pair_b = b;
  const double eigenvalue_a = eigen_pair_a->eigenvalue;
  const double eigenvalue_b = eigen_pair_b->eigenvalue;
  return (eigenvalue_a < eigenvalue_b) - (eigenvalue_b < eigenvalue_a);
}

int solve_poisson_x_data_initialize(
    id<MTLDevice> device,
    const domain_t * const domain,
    solve_poisson_x_data_t * const solve_poisson_x_data,
    id<MTLBuffer> physical,
    id<MTLBuffer> spectral
) {
  int return_value = 0;
  const size_t nx = domain->x_coordinate.nitems;
  const size_t ny = domain->y_coordinate.nitems;
  double ** const eigenvalues = &solve_poisson_x_data->eigenvalues;
  id<MTLBuffer> forward_operator = create_shared_buffer_or_die(device, nx * nx * sizeof(float));
  id<MTLBuffer> backward_operator = create_shared_buffer_or_die(device, nx * nx * sizeof(float));
  *eigenvalues = memory_alloc(nx, sizeof(double));
  // apply symmetrization and pass main/sub diagonal components to the eigendecomposition engine
  const coordinate_t * const x_coordinate = &domain->x_coordinate;
  const tridiagonal_t * const center_laplace_operators = &x_coordinate->center_laplace_operators;
  const double * const face_scale_factors = x_coordinate->face_scale_factors;
  const double * const center_scale_factors = x_coordinate->center_scale_factors;
  double * const main_diagonals = memory_alloc(nx, sizeof(double));
  double * const sub_diagonals = memory_alloc(nx - 1, sizeof(double));
  double * const eigenvectors_transposed = memory_alloc(nx * nx, sizeof(double));
  for (size_t n = 1; n <= nx; n++) {
    double * const main_diagonal = main_diagonals + n - 1;
    *main_diagonal = center_laplace_operators->main_diagonals[n];
    // impose neumann boundary conditions
    if (1 == n) {
      *main_diagonal += center_laplace_operators->lower_diagonals[n];
    }
    if (nx == n) {
      *main_diagonal += center_laplace_operators->upper_diagonals[n];
    }
  }
  for (size_t n = 2; n < nx + 1; n++) {
    sub_diagonals[n - 2] = 1.
      / sqrt(center_scale_factors[n - 1])
      / sqrt(center_scale_factors[n])
      / face_scale_factors[n];
  }
  // find eigenvalues / eigenvectors
  if (0 != compute_eigendecomposition(
      8,
      nx,
      main_diagonals,
      sub_diagonals,
      *eigenvalues,
      eigenvectors_transposed
  )) {
    NSLog(@"[Eigendecomposition Error] failed to converge (nx: %lu)", (unsigned long)nx);
    return_value = 1;
    goto abort;
  }
  if (0 != sort_eigendecomposition(nx, compare_eigen_pairs, *eigenvalues, eigenvectors_transposed)) {
    NSLog(@"[Eigendecomposition Error] failed to sort eigenpairs (nx: %lu)", (unsigned long)nx);
    return_value = 1;
    goto abort;
  }
  // apply symmetrization operator to find forward / backward operators (between physical and spectral domains)
  // NOTE: notice the index difference (scale factors are defined on the domain whereas operators are pure matrices not recognizing the domain)
  float * const ptr_forward_operator = [forward_operator contents];
  float * const ptr_backward_operator = [backward_operator contents];
  for (size_t i = 0; i < nx; i++) {
    for (size_t j = 0; j < nx; j++) {
      ptr_forward_operator[i * nx + j] = eigenvectors_transposed[i * nx + j] * sqrt(center_scale_factors[j + 1]);
    }
  }
  for (size_t i = 0; i < nx; i++) {
    for (size_t j = 0; j < nx; j++) {
      ptr_backward_operator[i * nx + j] = 1. / sqrt(center_scale_factors[i + 1]) * eigenvectors_transposed[j * nx + i];
    }
  }
  // prepare matrix multiplication instances
  solve_poisson_x_data->matrix_multiplication = [
    [MPSMatrixMultiplication alloc]
      initWithDevice:device
      transposeLeft:NO
      transposeRight:YES
      resultRows:ny
      resultColumns:nx
      interiorColumns:nx
      alpha:1.
      beta:0.
  ];
  MPSMatrixDescriptor * const desc_operator = [
    MPSMatrixDescriptor
      matrixDescriptorWithRows:nx
      columns:nx
      rowBytes:nx * sizeof(float)
      dataType:MPSDataTypeFloat32
  ];
  MPSMatrixDescriptor * const desc_inout = [
    MPSMatrixDescriptor
      matrixDescriptorWithRows:ny
      columns:nx
      rowBytes:nx * sizeof(float)
      dataType:MPSDataTypeFloat32
  ];
  solve_poisson_x_data->forward_operator = [
    [MPSMatrix alloc]
      initWithBuffer:forward_operator
      descriptor:desc_operator
  ];
  solve_poisson_x_data->backward_operator = [
    [MPSMatrix alloc]
      initWithBuffer:backward_operator
      descriptor:desc_operator
  ];
  solve_poisson_x_data->physical = [
    [MPSMatrix alloc]
      initWithBuffer:physical
      descriptor:desc_inout
  ];
  solve_poisson_x_data->spectral = [
    [MPSMatrix alloc]
      initWithBuffer:spectral
      descriptor:desc_inout
  ];
abort:
  // clean-up
  memory_free(main_diagonals);
  memory_free(sub_diagonals);
  memory_free(eigenvectors_transposed);
  return return_value;
}

int solve_poisson_x(
    solve_poisson_x_data_t * const solve_poisson_x_data,
    MPSCommandBuffer * const command_buffer,
    const bool is_forward
) {
  MPSMatrixMultiplication * const matrix_multiplication
    = solve_poisson_x_data->matrix_multiplication;
  MPSMatrix * const physical = solve_poisson_x_data->physical;
  MPSMatrix * const spectral = solve_poisson_x_data->spectral;
  if (is_forward) {
    MPSMatrix * const operator = solve_poisson_x_data->forward_operator;
    [
      matrix_multiplication
        encodeToCommandBuffer:command_buffer
        leftMatrix:physical
        rightMatrix:operator
        resultMatrix:spectral
    ];
  } else {
    MPSMatrix * const operator = solve_poisson_x_data->backward_operator;
    [
      matrix_multiplication
        encodeToCommandBuffer:command_buffer
        leftMatrix:spectral
        rightMatrix:operator
        resultMatrix:physical
    ];
  }
  return 0;
}

