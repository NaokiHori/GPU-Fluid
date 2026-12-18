#include <math.h>
#include "parameter.h"
#include "./compute_convective_rate.h"

int compute_convective_rate_data_initialize(
    id<MTLDevice> device,
    const domain_t * const domain,
    compute_convective_rate_data_t * const compute_convective_rate_data
) {
  const size_t nx = domain->phys_nitems[0];
  const size_t ny = domain->phys_nitems[1];
  // largest retained wavenumbers
  const double kx_max = 2. * PI / domain->lengths[0] * (double)(domain->spec_nitems[0] - 1);
  const double ky_max = 2. * PI / domain->lengths[1] * (double)((domain->spec_nitems[1] - 1) / 2);
  NSUInteger * const threadgroup_width = &compute_convective_rate_data->threadgroup_width;
  NSUInteger * const threadgroup_height = &compute_convective_rate_data->threadgroup_height;
  *threadgroup_width = 16;
  *threadgroup_height = 16;
  if (0 != compute_pipeline_initialize(
      device,
      "src/integrate/decide_time_step_size/compute_convective_rate.metal",
      "compute_convective_rate",
      @{
        @"NX": @(nx),
        @"NY": @(ny),
        @"KX_MAX": @(kx_max),
        @"KY_MAX": @(ky_max),
        @"MAX_SIMD_GROUPS": @(COMPUTE_PIPELINE_MAX_SIMD_GROUPS),
      },
      MTLSizeMake(*threadgroup_width, *threadgroup_height, 1),
      &compute_convective_rate_data->compute_pipeline
  )) {
    return 1;
  }
  if (0 != compute_pipeline_check_simd_groups(
      "compute_convective_rate",
      &compute_convective_rate_data->compute_pipeline
  )) {
    return 1;
  }
  NSUInteger * const num_groups_x = &compute_convective_rate_data->num_groups_x;
  NSUInteger * const num_groups_y = &compute_convective_rate_data->num_groups_y;
  *num_groups_x = (nx + *threadgroup_width - 1) / *threadgroup_width;
  *num_groups_y = (ny + *threadgroup_height - 1) / *threadgroup_height;
  return 0;
}

int compute_convective_rate(
    compute_convective_rate_data_t * const compute_convective_rate_data,
    id<MTLBuffer> mtl_buffer_convective_rate_maxs,
    id<MTLComputeCommandEncoder> encoder,
    flow_solver_t * const flow_solver
) {
  [encoder setComputePipelineState:compute_convective_rate_data->compute_pipeline.pipeline_state];
  [encoder setBuffer:flow_solver->phys_ux offset:0 atIndex:0];
  [encoder setBuffer:flow_solver->phys_uy offset:0 atIndex:1];
  [encoder setBuffer:mtl_buffer_convective_rate_maxs offset:0 atIndex:2];
  MTLSize groups_size = MTLSizeMake(
      compute_convective_rate_data->num_groups_x,
      compute_convective_rate_data->num_groups_y,
      1
  );
  [encoder dispatchThreadgroups:groups_size threadsPerThreadgroup:compute_convective_rate_data->compute_pipeline.threadgroup_size];
  return 0;
}
