#include "./multiply_on_grids.h"

int multiply_on_grids_data_initialize(
    id<MTLDevice> device,
    const domain_t * const domain,
    multiply_on_grids_data_t * const multiply_on_grids_data
) {
  const size_t nitems = domain->phys_nitems[0] * domain->phys_nitems[1];
  if (0 != compute_pipeline_initialize(
      device,
      "src/integrate/multiply_on_grids.metal",
      "multiply_on_grids",
      @{
        @"NITEMS": @(nitems),
      },
      MTLSizeMake(256, 1, 1),
      &multiply_on_grids_data->compute_pipeline
  )) {
    return 1;
  }
  return 0;
}

int multiply_on_grids(
    const domain_t * const domain,
    multiply_on_grids_data_t * const multiply_on_grids_data,
    id<MTLComputeCommandEncoder> encoder,
    id<MTLBuffer> a,
    id<MTLBuffer> b,
    id<MTLBuffer> out
) {
  const size_t nitems = domain->phys_nitems[0] * domain->phys_nitems[1];
  [encoder setComputePipelineState:multiply_on_grids_data->compute_pipeline.pipeline_state];
  [encoder setBuffer:a offset:0 atIndex:0];
  [encoder setBuffer:b offset:0 atIndex:1];
  [encoder setBuffer:out offset:0 atIndex:2];
  [encoder dispatchThreads:MTLSizeMake(nitems, 1, 1) threadsPerThreadgroup:multiply_on_grids_data->compute_pipeline.threadgroup_size];
  return 0;
}
