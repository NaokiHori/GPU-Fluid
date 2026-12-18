#if !defined(TRANSFORM_H)
#define TRANSFORM_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <stdbool.h>
#include "compute_pipeline.h"
#include "domain.h"

typedef struct {
  size_t spec_nitems[NDIMS];
  size_t phys_nitems[NDIMS];
  compute_pipeline_t pad_pipeline;
  compute_pipeline_t clip_pipeline;
  id<MTLBuffer> fft_buffer;
  MPSGraph * graph;
  MPSGraphTensor * forward_input;
  MPSGraphTensor * forward_output;
  MPSGraphTensor * backward_input;
  MPSGraphTensor * backward_output;
} transform_data_t;

typedef struct {
  bool is_forward;
  id<MTLBuffer> spectral;
  id<MTLBuffer> physical;
  MPSGraphTensorDataDictionary * feeds;
  MPSGraphTensorDataDictionary * results;
} transform_plan_t;

extern int transform_data_initialize(
    id<MTLDevice> device,
    const size_t spec_nitems[NDIMS],
    const size_t phys_nitems[NDIMS],
    transform_data_t * const transform_data
);

extern int transform_plan_initialize(
    const transform_data_t * const transform_data,
    const bool is_forward,
    id<MTLBuffer> spectral,
    id<MTLBuffer> physical,
    transform_plan_t * const transform_plan
);

extern int transform_plan_finalize(
    transform_plan_t * const transform_plan
);

extern int transform_data_finalize(
    transform_data_t * const transform_data
);

extern int transform(
    const transform_data_t * const transform_data,
    const transform_plan_t * const transform_plan,
    MPSCommandBuffer * const command_buffer
);

#endif // TRANSFORM_H
