#include <errno.h>
#include <math.h>
#include <stdio.h>
#include "parameter.h"
#include "shared_buffer.h"
#include "./visualize.h"

#define ROOT_DIRECTORY "output/image/"

static const size_t BYTES_PIXEL = 3;

int visualize_data_initialize(
    id<MTLDevice> device,
    const domain_t * const domain,
    const size_t width,
    const size_t height,
    visualize_data_t * const visualize_data
) {
  const size_t nkx = domain->spec_nitems[0];
  const size_t nky = domain->spec_nitems[1];
  // vorticity whose absolute value is larger than this is saturated
  const double vorticity_range = 4.;
  visualize_data->width = width;
  visualize_data->height = height;
  for (size_t dim = 0; dim < NDIMS; dim++) {
    visualize_data->spec_nitems[dim] = domain->spec_nitems[dim];
  }
  NSDictionary * const macros = @{
    @"NKX": @(nkx),
    @"NKY": @(nky),
    @"KY": @((nky - 1) / 2),
    @"DKX": @(2. * PI / domain->lengths[0]),
    @"DKY": @(2. * PI / domain->lengths[1]),
    @"WIDTH": @(width),
    @"HEIGHT": @(height),
    @"VORTICITY_RANGE": @(vorticity_range),
    @"SCALE": @((double)(width * height) / (double)(domain->phys_nitems[0] * domain->phys_nitems[1])),
  };
  if (0 != compute_pipeline_initialize(
      device,
      "src/visualize.metal",
      "compute_vorticity",
      macros,
      MTLSizeMake(16, 16, 1),
      &visualize_data->vorticity_pipeline
  )) {
    return 1;
  }
  if (0 != compute_pipeline_initialize(
      device,
      "src/visualize.metal",
      "colormap",
      macros,
      MTLSizeMake(16, 16, 1),
      &visualize_data->colormap_pipeline
  )) {
    return 1;
  }
  visualize_data->mtl_buffer_vorticity = create_shared_buffer_or_die(device, nky * nkx * 2 * sizeof(float));
  visualize_data->mtl_buffer_vorticity_image = create_shared_buffer_or_die(device, width * height * sizeof(float));
  // spectral vorticity is padded by zero (or clipped) to have the same number of modes as pixels
  if (0 != transform_data_initialize(
      device,
      domain->spec_nitems,
      (size_t [NDIMS]){width, height},
      &visualize_data->transform_data
  )) {
    return 1;
  }
  if (0 != transform_plan_initialize(
      &visualize_data->transform_data,
      false,
      visualize_data->mtl_buffer_vorticity,
      visualize_data->mtl_buffer_vorticity_image,
      &visualize_data->transform_plan
  )) {
    return 1;
  }
  // ppm buffer
  visualize_data->mtl_buffer_image = create_shared_buffer_or_die(
      device,
      width * height * BYTES_PIXEL * sizeof(uint8_t)
  );
  return 0;
}

static int process_on_gpu_visualize(
    MPSCommandBuffer * const command_buffer,
    visualize_data_t * const visualize_data,
    const flow_field_t * const flow_field
) {
  // vorticity in the spectral space
  {
    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    [encoder setComputePipelineState:visualize_data->vorticity_pipeline.pipeline_state];
    [encoder setBuffer:flow_field->ux offset:0 atIndex:0];
    [encoder setBuffer:flow_field->uy offset:0 atIndex:1];
    [encoder setBuffer:visualize_data->mtl_buffer_vorticity offset:0 atIndex:2];
    MTLSize grid_size = MTLSizeMake(visualize_data->spec_nitems[0], visualize_data->spec_nitems[1], 1);
    [encoder dispatchThreads:grid_size threadsPerThreadgroup:visualize_data->vorticity_pipeline.threadgroup_size];
    [encoder endEncoding];
  }
  // to pixels
  if (0 != transform(
      &visualize_data->transform_data,
      &visualize_data->transform_plan,
      command_buffer
  )) {
    return 1;
  }
  // color
  {
    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    [encoder setComputePipelineState:visualize_data->colormap_pipeline.pipeline_state];
    [encoder setBuffer:visualize_data->mtl_buffer_vorticity_image offset:0 atIndex:0];
    [encoder setBuffer:visualize_data->mtl_buffer_image offset:0 atIndex:1];
    MTLSize grid_size = MTLSizeMake(visualize_data->width, visualize_data->height, 1);
    [encoder dispatchThreads:grid_size threadsPerThreadgroup:visualize_data->colormap_pipeline.threadgroup_size];
    [encoder endEncoding];
  }
  return 0;
}

static int process_on_cpu_visualize(
    visualize_data_t * const visualize_data,
    const size_t index
) {
  const size_t width = visualize_data->width;
  const size_t height = visualize_data->height;
  char file_name[128] = {'\0'};
  snprintf(file_name, sizeof(file_name), ROOT_DIRECTORY "%08zu.ppm", index);
  errno = 0;
  FILE * const fp = fopen(file_name, "w");
  if (NULL == fp) {
    perror(file_name);
    return 1;
  }
  fprintf(fp, "P6\n%zu %zu\n255\n", width, height);
  const uint8_t * const image = [visualize_data->mtl_buffer_image contents];
  fwrite(image, sizeof(uint8_t), width * height * BYTES_PIXEL, fp);
  fclose(fp);
  return 0;
}

int visualize(
    id<MTLCommandQueue> queue,
    visualize_data_t * const visualize_data,
    const size_t index,
    const flow_field_t * const flow_field
) {
  MPSCommandBuffer * const command_buffer = [MPSCommandBuffer commandBufferFromCommandQueue:queue];
  if (0 != process_on_gpu_visualize(command_buffer, visualize_data, flow_field)) {
    return 1;
  }
  [command_buffer commit];
  [command_buffer waitUntilCompleted];
  if (MTLCommandBufferStatusError == command_buffer.status) {
    NSLog(@"[Command Buffer Error] %@", command_buffer.error);
    return 1;
  }
  process_on_cpu_visualize(visualize_data, index);
  return 0;
}
