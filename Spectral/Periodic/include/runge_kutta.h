#if !defined(RUNGE_KUTTA_H)
#define RUNGE_KUTTA_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "compute_pipeline.h"
#include "domain.h"

#define N_RUNGE_KUTTA_STEPS 3

// Low-storage Runge-Kutta method (Williamson, J. Comput. Phys. (35), 1980)
//   along with the integrating-factor technique for the diffusion term
typedef struct {
  compute_pipeline_t compute_pipeline;
  size_t nitems;
  size_t step;
  id<MTLBuffer> mtl_buffer_dt;
  id<MTLBuffer> integrating_factor_coefficients;
  id<MTLBuffer> gradients;
} runge_kutta_t;

extern int runge_kutta_initialize(
    id<MTLDevice> device,
    const domain_t * const domain,
    const double viscosity,
    runge_kutta_t * const runge_kutta
);

// register a buffer to which the time-step size is written
extern int runge_kutta_set_time_step_size(
    runge_kutta_t * const runge_kutta,
    id<MTLBuffer> mtl_buffer_dt
);

// integrate dp / dt + C p = q in time
extern int runge_kutta_update(
    runge_kutta_t * const runge_kutta,
    id<MTLComputeCommandEncoder> encoder,
    id<MTLBuffer> q,
    id<MTLBuffer> p
);

#endif // RUNGE_KUTTA_H
