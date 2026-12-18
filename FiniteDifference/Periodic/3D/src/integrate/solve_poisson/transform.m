#include "memory.h"
#include "parameter.h"
#include "./transform.h"

static int transform_initialize(
    MPSGraph * const graph,
    const NSUInteger nx,
    const NSUInteger ny,
    const NSUInteger nz,
    id<MTLBuffer> mtl_buffer_physical,
    id<MTLBuffer> mtl_buffer_spectral,
    xy_fft_plan_t * const plan
) {
  const NSUInteger nxh = nx / 2 + 1;
  // tensor data used by forward and backward
  MPSGraphTensorData * const tensor_data_physical = [
    [MPSGraphTensorData alloc]
      initWithMTLBuffer:mtl_buffer_physical
      shape:@[@(nz), @(ny), @(nx)]
      dataType:MPSDataTypeFloat32
  ];
  MPSGraphTensorData * const tensor_data_spectral = [
    [MPSGraphTensorData alloc]
      initWithMTLBuffer:mtl_buffer_spectral
      shape:@[@(nz), @(ny), @(nxh)]
      dataType:MPSDataTypeComplexFloat32
  ];
  // forward
  {
    MPSGraphTensor * const tensor_input = [
      graph
        placeholderWithShape:@[@(nz), @(ny), @(nx)]
        dataType:MPSDataTypeFloat32
        name:@"tensor_input_forward"
    ];
    MPSGraphFFTDescriptor * const desc = [MPSGraphFFTDescriptor descriptor];
    desc.inverse = NO;
    desc.scalingMode = MPSGraphFFTScalingModeNone;
    MPSGraphTensor * const tensor_output = [
      graph
        realToHermiteanFFTWithTensor:tensor_input
        axes:@[@1, @2]
        descriptor:desc
        name:@"tensor_output_forward"
    ];
    plan->forward_feeds = @{tensor_input: tensor_data_physical};
    plan->forward_results_dictionary = @{tensor_output: tensor_data_spectral};
  }
  // backward
  {
    MPSGraphTensor * const tensor_input = [
      graph
        placeholderWithShape:@[@(nz), @(ny), @(nxh)]
        dataType:MPSDataTypeComplexFloat32
        name:@"tensor_input_backward"
    ];
    MPSGraphFFTDescriptor * const desc = [MPSGraphFFTDescriptor descriptor];
    desc.inverse = YES;
    desc.scalingMode = MPSGraphFFTScalingModeSize;
    desc.roundToOddHermitean = 1 == nx % 2;
    MPSGraphTensor * const tensor_output = [
      graph
        HermiteanToRealFFTWithTensor:tensor_input
        axes:@[@1, @2]
        descriptor:desc
        name:@"tensor_output_backward"
    ];
    plan->backward_feeds = @{tensor_input: tensor_data_spectral};
    plan->backward_results_dictionary = @{tensor_output: tensor_data_physical};
  }
  return 0;
}

int transform_data_initialize(
    MPSGraph * const graph,
    const domain_t * const domain,
    id<MTLBuffer> buffer_physical,
    id<MTLBuffer> buffer_intermediate,
    transform_data_t * const transform_data
) {
  const double lx = domain->x_coordinate.length;
  const double ly = domain->y_coordinate.length;
  const size_t nx = domain->x_coordinate.nitems;
  const size_t ny = domain->y_coordinate.nitems;
  const size_t nz = domain->z_coordinate.nitems;
  const size_t nxh = nx / 2 + 1;
  double ** const x_eigenvalues = &transform_data->x_eigenvalues;
  double ** const y_eigenvalues = &transform_data->y_eigenvalues;
  *x_eigenvalues = memory_alloc(nxh, sizeof(double));
  *y_eigenvalues = memory_alloc(ny, sizeof(double));
  for (size_t n = 0; n < nxh; n++) {
    (*x_eigenvalues)[n] = - pow(2. / lx * nx * sin(PI * n / nx), 2.);
  }
  for (size_t n = 0; n < ny; n++) {
    (*y_eigenvalues)[n] = - pow(2. / ly * ny * sin(PI * n / ny), 2.);
  }
  if (0 != transform_initialize(
      graph,
      nx,
      ny,
      nz,
      buffer_physical,
      buffer_intermediate,
      &transform_data->fft_plan
  )) {
    return 1;
  }
  return 0;
}

int transform(
    MPSGraph * const graph,
    transform_data_t * const transform_data,
    MPSCommandBuffer * const command_buffer,
    const bool is_forward
) {
  xy_fft_plan_t * const fft_plan = &transform_data->fft_plan;
  if (is_forward) {
    [
      graph
        encodeToCommandBuffer:command_buffer
        feeds:fft_plan->forward_feeds
        targetOperations:nil
        resultsDictionary:fft_plan->forward_results_dictionary
        executionDescriptor:nil
    ];
  } else {
    [
      graph
        encodeToCommandBuffer:command_buffer
        feeds:fft_plan->backward_feeds
        targetOperations:nil
        resultsDictionary:fft_plan->backward_results_dictionary
        executionDescriptor:nil
    ];
  }
  return 0;
}

