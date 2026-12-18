#include "parameter.h"
#include "shared_buffer.h"
#include "./check_divergence.h"

int check_divergence_data_initialize(
    id<MTLDevice> device,
    const domain_t * const domain,
    check_divergence_data_t * const check_divergence_data
) {
  const size_t nkx = domain->spec_nitems[0];
  const size_t nky = domain->spec_nitems[1];
  NSUInteger * const threadgroup_width = &check_divergence_data->threadgroup_width;
  NSUInteger * const threadgroup_height = &check_divergence_data->threadgroup_height;
  *threadgroup_width = 16;
  *threadgroup_height = 16;
  if (0 != compute_pipeline_initialize(
      device,
      "src/monitor/check_divergence.metal",
      "check_divergence",
      @{
        @"NKX": @(nkx),
        @"NKY": @(nky),
        @"KY": @((nky - 1) / 2),
        @"DKX": @(2. * PI / domain->lengths[0]),
        @"DKY": @(2. * PI / domain->lengths[1]),
        @"SCALE": @(1. / (double)(domain->phys_nitems[0] * domain->phys_nitems[1])),
        @"MAX_SIMD_GROUPS": @(COMPUTE_PIPELINE_MAX_SIMD_GROUPS),
      },
      MTLSizeMake(*threadgroup_width, *threadgroup_height, 1),
      &check_divergence_data->compute_pipeline
  )) {
    return 1;
  }
  if (0 != compute_pipeline_check_simd_groups(
      "check_divergence",
      &check_divergence_data->compute_pipeline
  )) {
    return 1;
  }
  NSUInteger * const num_groups_x = &check_divergence_data->num_groups_x;
  NSUInteger * const num_groups_y = &check_divergence_data->num_groups_y;
  *num_groups_x = (nkx + *threadgroup_width - 1) / *threadgroup_width;
  *num_groups_y = (nky + *threadgroup_height - 1) / *threadgroup_height;
  check_divergence_data->max_num_threadgroups = *num_groups_x * *num_groups_y;
  check_divergence_data->mtl_buffer_divergence_maxs = create_shared_buffer_or_die(
      device,
      check_divergence_data->max_num_threadgroups * sizeof(float)
  );
  return 0;
}

int process_on_gpu_check_divergence(
    id<MTLComputeCommandEncoder> encoder,
    check_divergence_data_t * const check_divergence_data,
    const flow_field_t * const flow_field
) {
  [encoder setComputePipelineState:check_divergence_data->compute_pipeline.pipeline_state];
  [encoder setBuffer:flow_field->ux offset:0 atIndex:0];
  [encoder setBuffer:flow_field->uy offset:0 atIndex:1];
  [encoder setBuffer:check_divergence_data->mtl_buffer_divergence_maxs offset:0 atIndex:2];
  MTLSize groups_size = MTLSizeMake(
      check_divergence_data->num_groups_x,
      check_divergence_data->num_groups_y,
      1
  );
  [encoder dispatchThreadgroups:groups_size threadsPerThreadgroup:check_divergence_data->compute_pipeline.threadgroup_size];
  return 0;
}

int process_on_cpu_check_divergence(
    check_divergence_data_t * const check_divergence_data,
    double * const max_divergence
) {
  *max_divergence = 0.;
  const float * const divergence_maxs = [check_divergence_data->mtl_buffer_divergence_maxs contents];
  for (NSUInteger n = 0; n < check_divergence_data->max_num_threadgroups; n++) {
    *max_divergence = fmax(*max_divergence, divergence_maxs[n]);
  }
  return 0;
}
