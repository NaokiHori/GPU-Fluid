#if !defined(SOLVE_IMPLICIT_Z_H)
#define SOLVE_IMPLICIT_Z_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "compute_pipeline.h"
#include "domain.h"
#include "flow_solver.h"
#include "runge_kutta.h"

typedef struct {
  compute_pipeline_t factorize_compute_pipeline;
  compute_pipeline_t solve_compute_pipeline;
  id<MTLBuffer> lower_diagonals;
  id<MTLBuffer> upper_diagonals;
  id<MTLBuffer> factorized_lower_diagonals;
  id<MTLBuffer> factorized_upper_diagonals;
  id<MTLBuffer> factorized_pivots_inv;
} solve_implicit_z_data_t;

extern int solve_implicit_z_data_initialize(
    id<MTLDevice> device,
    const domain_t * const domain,
    solve_implicit_z_data_t * const solve_implicit_z_data
);

extern int solve_implicit_z_factorize(
    solve_implicit_z_data_t * const solve_implicit_z_data,
    id<MTLComputeCommandEncoder> encoder,
    id<MTLBuffer> mtl_buffer_dt,
    const float off_diagonal_prefactors[N_RUNGE_KUTTA_STEPS * N_FIELDS]
);

extern int solve_implicit_z(
    const domain_t * const domain,
    solve_implicit_z_data_t * const solve_implicit_z_data,
    id<MTLComputeCommandEncoder> encoder,
    const size_t runge_kutta_step,
    flow_solver_t * const flow_solver
);

#endif // SOLVE_IMPLICIT_Z_H
