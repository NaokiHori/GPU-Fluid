#if !defined(SOLVE_POISSON_X_H)
#define SOLVE_POISSON_X_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include "domain.h"

typedef struct {
  MPSMatrixMultiplication * matrix_multiplication;
  MPSMatrix * physical;
  MPSMatrix * spectral;
  MPSMatrix * forward_operator;
  MPSMatrix * backward_operator;
  double * eigenvalues;
} solve_poisson_x_data_t;

extern int solve_poisson_x_data_initialize(
    id<MTLDevice> device,
    const domain_t * const domain,
    solve_poisson_x_data_t * const solve_poisson_x_data,
    id<MTLBuffer> physical,
    id<MTLBuffer> spectral
);

extern int solve_poisson_x(
    solve_poisson_x_data_t * const solve_poisson_x_data,
    MPSCommandBuffer * const command_buffer,
    const bool is_forward
);

#endif // SOLVE_POISSON_X_H
