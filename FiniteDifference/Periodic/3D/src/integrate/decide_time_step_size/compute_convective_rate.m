#include "./compute_convective_rate.h"

int compute_convective_rate_data_initialize(
    id<MTLDevice> device,
    const domain_t * const domain,
    compute_convective_rate_data_t * const compute_convective_rate_data
) {
  const size_t nx = domain->x_coordinate.nitems;
  const size_t ny = domain->y_coordinate.nitems;
  const size_t nz = domain->z_coordinate.nitems;
  const double lx = domain->x_coordinate.length;
  const double ly = domain->y_coordinate.length;
  NSUInteger * const threadgroup_width = &compute_convective_rate_data->threadgroup_width;
  NSUInteger * const threadgroup_height = &compute_convective_rate_data->threadgroup_height;
  NSUInteger * const threadgroup_depth = &compute_convective_rate_data->threadgroup_depth;
  *threadgroup_width = 8;
  *threadgroup_height = 8;
  *threadgroup_depth = 4;
  if (0 != compute_pipeline_initialize(
      device,
      "src/integrate/decide_time_step_size/compute_convective_rate.metal",
      "compute_convective_rate",
      @{
        @"NX": @(nx),
        @"NY": @(ny),
        @"NZ": @(nz),
        @"HX": @(lx / nx),
        @"HY": @(ly / ny),
        @"MAX_SIMD_GROUPS": @(COMPUTE_PIPELINE_MAX_SIMD_GROUPS),
      },
      MTLSizeMake(*threadgroup_width, *threadgroup_height, *threadgroup_depth),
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
  NSUInteger * const num_groups_z = &compute_convective_rate_data->num_groups_z;
  *num_groups_x = (nx + *threadgroup_width - 1) / *threadgroup_width;
  *num_groups_y = (ny + *threadgroup_height - 1) / *threadgroup_height;
  *num_groups_z = (nz + *threadgroup_depth - 1) / *threadgroup_depth;
  return 0;
}

int compute_convective_rate(
    const domain_t * const domain,
    compute_convective_rate_data_t * const compute_convective_rate_data,
    id<MTLBuffer> mtl_buffer_convective_rate_maxs,
    id<MTLComputeCommandEncoder> encoder,
    flow_field_t * const flow_field
) {
  [encoder setComputePipelineState:compute_convective_rate_data->compute_pipeline.pipeline_state];
  [encoder setBuffer:domain->z_coordinate.mtl_buffer_center_scale_factors offset:0 atIndex:0];
  [encoder setBuffer:flow_field->ux offset:0 atIndex:1];
  [encoder setBuffer:flow_field->uy offset:0 atIndex:2];
  [encoder setBuffer:flow_field->uz offset:0 atIndex:3];
  [encoder setBuffer:mtl_buffer_convective_rate_maxs offset:0 atIndex:4];
  MTLSize groupsSize = MTLSizeMake(
      compute_convective_rate_data->num_groups_x,
      compute_convective_rate_data->num_groups_y,
      compute_convective_rate_data->num_groups_z
  );
  [encoder dispatchThreadgroups:groupsSize threadsPerThreadgroup:compute_convective_rate_data->compute_pipeline.threadgroup_size];
  return 0;
}

