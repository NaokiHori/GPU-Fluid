#include <math.h>
#include "parameter.h"
#include "runge_kutta.h"
#include "shared_buffer.h"

// coefficients of Williamson (1980): alpha, beta, and gamma (increment of stage time) of each stage
static const float coefficients[N_RUNGE_KUTTA_STEPS][3] = {
  {    0. /   1.,  1. /  3., 1. /  3.},
  {  - 5. /   9., 15. / 16., 5. / 12.},
  {- 153. / 128.,  8. / 15., 1. /  4.},
};

int runge_kutta_initialize(
    id<MTLDevice> device,
    const domain_t * const domain,
    const double viscosity,
    runge_kutta_t * const runge_kutta
) {
  const size_t nkx = domain->spec_nitems[0];
  const size_t nky = domain->spec_nitems[1];
  const size_t nitems = nky * nkx;
  runge_kutta->nitems = nitems;
  runge_kutta->step = 0;
  runge_kutta->mtl_buffer_dt = nil;
  if (0 != compute_pipeline_initialize(
      device,
      "src/runge_kutta.metal",
      "runge_kutta_update",
      @{
        @"NITEMS": @(nitems),
      },
      MTLSizeMake(256, 1, 1),
      &runge_kutta->compute_pipeline
  )) {
    return 1;
  }
  runge_kutta->integrating_factor_coefficients = create_shared_buffer_or_die(device, nitems * sizeof(float));
  runge_kutta->gradients = create_shared_buffer_or_die(device, nitems * 2 * sizeof(float));
  // C = nu k^2
  const size_t ky_max = (nky - 1) / 2;
  float * const ptr_coefficients = [runge_kutta->integrating_factor_coefficients contents];
  for (size_t j = 0; j < nky; j++) {
    const double ky = 2. * PI / domain->lengths[1] * (j <= ky_max ? (double)j : (double)j - (double)nky);
    for (size_t i = 0; i < nkx; i++) {
      const double kx = 2. * PI / domain->lengths[0] * (double)i;
      ptr_coefficients[j * nkx + i] = viscosity * (kx * kx + ky * ky);
    }
  }
  return 0;
}

int runge_kutta_set_time_step_size(
    runge_kutta_t * const runge_kutta,
    id<MTLBuffer> mtl_buffer_dt
) {
  if (0 != runge_kutta->step) {
    NSLog(@"[Runge-Kutta Error] time-step size cannot be changed in the middle of integration");
    return 1;
  }
  runge_kutta->mtl_buffer_dt = mtl_buffer_dt;
  return 0;
}

int runge_kutta_update(
    runge_kutta_t * const runge_kutta,
    id<MTLComputeCommandEncoder> encoder,
    id<MTLBuffer> q,
    id<MTLBuffer> p
) {
  if (nil == runge_kutta->mtl_buffer_dt) {
    NSLog(@"[Runge-Kutta Error] time-step size is not set");
    return 1;
  }
  [encoder setComputePipelineState:runge_kutta->compute_pipeline.pipeline_state];
  [encoder setBytes:coefficients[runge_kutta->step] length:3 * sizeof(float) atIndex:0];
  [encoder setBuffer:runge_kutta->mtl_buffer_dt offset:0 atIndex:1];
  [encoder setBuffer:runge_kutta->integrating_factor_coefficients offset:0 atIndex:2];
  [encoder setBuffer:q offset:0 atIndex:3];
  [encoder setBuffer:p offset:0 atIndex:4];
  [encoder setBuffer:runge_kutta->gradients offset:0 atIndex:5];
  MTLSize grid_size = MTLSizeMake(runge_kutta->nitems, 1, 1);
  [encoder dispatchThreads:grid_size threadsPerThreadgroup:runge_kutta->compute_pipeline.threadgroup_size];
  runge_kutta->step = (runge_kutta->step + 1) % N_RUNGE_KUTTA_STEPS;
  return 0;
}
