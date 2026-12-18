#if !defined(DERIVATIVE_H)
#define DERIVATIVE_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "compute_pipeline.h"
#include "domain.h"

typedef struct {
  compute_pipeline_t x_compute_pipeline;
  compute_pipeline_t y_compute_pipeline;
} derivative_data_t;

extern int derivative_data_initialize(
    id<MTLDevice> device,
    const domain_t * const domain,
    derivative_data_t * const derivative_data
);

// dst = i kx src
extern int compute_x_derivative(
    const domain_t * const domain,
    derivative_data_t * const derivative_data,
    id<MTLComputeCommandEncoder> encoder,
    id<MTLBuffer> src,
    id<MTLBuffer> dst
);

// dst = i ky src
extern int compute_y_derivative(
    const domain_t * const domain,
    derivative_data_t * const derivative_data,
    id<MTLComputeCommandEncoder> encoder,
    id<MTLBuffer> src,
    id<MTLBuffer> dst
);

#endif // DERIVATIVE_H
