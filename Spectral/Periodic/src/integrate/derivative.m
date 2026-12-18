#include "parameter.h"
#include "./derivative.h"

int derivative_data_initialize(
    id<MTLDevice> device,
    const domain_t * const domain,
    derivative_data_t * const derivative_data
) {
  const size_t nkx = domain->spec_nitems[0];
  const size_t nky = domain->spec_nitems[1];
  NSDictionary * const macros = @{
    @"NKX": @(nkx),
    @"NKY": @(nky),
    @"KY": @((nky - 1) / 2),
    @"DKX": @(2. * PI / domain->lengths[0]),
    @"DKY": @(2. * PI / domain->lengths[1]),
  };
  if (0 != compute_pipeline_initialize(
      device,
      "src/integrate/derivative.metal",
      "compute_x_derivative",
      macros,
      MTLSizeMake(16, 16, 1),
      &derivative_data->x_compute_pipeline
  )) {
    return 1;
  }
  if (0 != compute_pipeline_initialize(
      device,
      "src/integrate/derivative.metal",
      "compute_y_derivative",
      macros,
      MTLSizeMake(16, 16, 1),
      &derivative_data->y_compute_pipeline
  )) {
    return 1;
  }
  return 0;
}

static int encode(
    const domain_t * const domain,
    const compute_pipeline_t * const compute_pipeline,
    id<MTLComputeCommandEncoder> encoder,
    id<MTLBuffer> src,
    id<MTLBuffer> dst
) {
  [encoder setComputePipelineState:compute_pipeline->pipeline_state];
  [encoder setBuffer:src offset:0 atIndex:0];
  [encoder setBuffer:dst offset:0 atIndex:1];
  MTLSize grid_size = MTLSizeMake(domain->spec_nitems[0], domain->spec_nitems[1], 1);
  [encoder dispatchThreads:grid_size threadsPerThreadgroup:compute_pipeline->threadgroup_size];
  return 0;
}

int compute_x_derivative(
    const domain_t * const domain,
    derivative_data_t * const derivative_data,
    id<MTLComputeCommandEncoder> encoder,
    id<MTLBuffer> src,
    id<MTLBuffer> dst
) {
  return encode(domain, &derivative_data->x_compute_pipeline, encoder, src, dst);
}

int compute_y_derivative(
    const domain_t * const domain,
    derivative_data_t * const derivative_data,
    id<MTLComputeCommandEncoder> encoder,
    id<MTLBuffer> src,
    id<MTLBuffer> dst
) {
  return encode(domain, &derivative_data->y_compute_pipeline, encoder, src, dst);
}
