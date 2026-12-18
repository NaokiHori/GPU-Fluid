#include "parameter.h"
#include "./compute_right_hand_side.h"

int compute_right_hand_side_data_initialize(
    id<MTLDevice> device,
    const domain_t * const domain,
    compute_right_hand_side_data_t * const compute_right_hand_side_data
) {
  const size_t nkx = domain->spec_nitems[0];
  const size_t nky = domain->spec_nitems[1];
  if (0 != compute_pipeline_initialize(
      device,
      "src/integrate/compute_right_hand_side.metal",
      "compute_right_hand_side",
      @{
        @"NKX": @(nkx),
        @"NKY": @(nky),
        @"KY": @((nky - 1) / 2),
        @"DKX": @(2. * PI / domain->lengths[0]),
        @"DKY": @(2. * PI / domain->lengths[1]),
      },
      MTLSizeMake(16, 16, 1),
      &compute_right_hand_side_data->compute_pipeline
  )) {
    return 1;
  }
  return 0;
}

int compute_right_hand_side(
    const domain_t * const domain,
    compute_right_hand_side_data_t * const compute_right_hand_side_data,
    id<MTLComputeCommandEncoder> encoder,
    id<MTLBuffer> spec_duxuxdx,
    id<MTLBuffer> spec_duxuydx,
    id<MTLBuffer> spec_duyuxdy,
    id<MTLBuffer> spec_duyuydy,
    id<MTLBuffer> right_hand_side_ux,
    id<MTLBuffer> right_hand_side_uy
) {
  [encoder setComputePipelineState:compute_right_hand_side_data->compute_pipeline.pipeline_state];
  [encoder setBuffer:spec_duxuxdx offset:0 atIndex:0];
  [encoder setBuffer:spec_duxuydx offset:0 atIndex:1];
  [encoder setBuffer:spec_duyuxdy offset:0 atIndex:2];
  [encoder setBuffer:spec_duyuydy offset:0 atIndex:3];
  [encoder setBuffer:right_hand_side_ux offset:0 atIndex:4];
  [encoder setBuffer:right_hand_side_uy offset:0 atIndex:5];
  MTLSize grid_size = MTLSizeMake(domain->spec_nitems[0], domain->spec_nitems[1], 1);
  [encoder dispatchThreads:grid_size threadsPerThreadgroup:compute_right_hand_side_data->compute_pipeline.threadgroup_size];
  return 0;
}
