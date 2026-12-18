#if !defined(MULTIPLY_ON_GRIDS_H)
#define MULTIPLY_ON_GRIDS_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "compute_pipeline.h"
#include "domain.h"

typedef struct {
  compute_pipeline_t compute_pipeline;
} multiply_on_grids_data_t;

extern int multiply_on_grids_data_initialize(
    id<MTLDevice> device,
    const domain_t * const domain,
    multiply_on_grids_data_t * const multiply_on_grids_data
);

// multiplication on each grid point in the physical space
extern int multiply_on_grids(
    const domain_t * const domain,
    multiply_on_grids_data_t * const multiply_on_grids_data,
    id<MTLComputeCommandEncoder> encoder,
    id<MTLBuffer> a,
    id<MTLBuffer> b,
    id<MTLBuffer> out
);

#endif // MULTIPLY_ON_GRIDS_H
