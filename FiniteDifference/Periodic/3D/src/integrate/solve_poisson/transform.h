#if !defined(TRANSFORM_H)
#define TRANSFORM_H

#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#import <Foundation/Foundation.h>

#include "compute_pipeline.h"
#include "domain.h"

typedef struct {
  MPSGraphTensorDataDictionary * forward_feeds;
  MPSGraphTensorDataDictionary * forward_results_dictionary;
  MPSGraphTensorDataDictionary * backward_feeds;
  MPSGraphTensorDataDictionary * backward_results_dictionary;
} xy_fft_plan_t;

typedef struct {
  xy_fft_plan_t fft_plan;
  double * x_eigenvalues;
  double * y_eigenvalues;
} transform_data_t;

extern int transform_data_initialize(
    MPSGraph * const graph,
    const domain_t * const domain,
    id<MTLBuffer> buffer_physical,
    id<MTLBuffer> buffer_spectral,
    transform_data_t * const transform_data
);

extern int transform(
    MPSGraph * const graph,
    transform_data_t * const transform_data,
    MPSCommandBuffer * const command_buffer,
    const bool is_forward
);

#endif // TRANSFORM_H
