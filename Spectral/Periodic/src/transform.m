#include "shared_buffer.h"
#include "transform.h"

int transform_data_initialize(
    id<MTLDevice> device,
    const size_t spec_nitems[NDIMS],
    const size_t phys_nitems[NDIMS],
    transform_data_t * const transform_data
) {
  const size_t nkx = spec_nitems[0];
  const size_t nky = spec_nitems[1];
  const size_t nx = phys_nitems[0];
  const size_t ny = phys_nitems[1];
  // largest wavenumber indices retained in the spectral space
  const size_t kx_max = nkx - 1;
  const size_t ky_max = (nky - 1) / 2;
  if (0 != nx % 2) {
    NSLog(@"[Transform Error] the number of physical grid points should be even: %zu", nx);
    return 1;
  }
  // size of the output of the real-to-Hermitian FFT
  const size_t nxh = nx / 2 + 1;
  for (size_t dim = 0; dim < NDIMS; dim++) {
    transform_data->spec_nitems[dim] = spec_nitems[dim];
    transform_data->phys_nitems[dim] = phys_nitems[dim];
  }
  NSDictionary * const macros = @{
    @"KX": @(kx_max),
    @"KY": @(ky_max),
    @"NKX": @(nkx),
    @"NKY": @(nky),
    @"NX": @(nx),
    @"NY": @(ny),
    @"NXH": @(nxh),
    // normalization of the backward transform
    @"SCALE": @(1. / (double)(nx * ny)),
  };
  if (0 != compute_pipeline_initialize(
      device,
      "src/transform.metal",
      "pad_spectral",
      macros,
      MTLSizeMake(16, 16, 1),
      &transform_data->pad_pipeline
  )) {
    return 1;
  }
  if (0 != compute_pipeline_initialize(
      device,
      "src/transform.metal",
      "clip_spectral",
      macros,
      MTLSizeMake(16, 16, 1),
      &transform_data->clip_pipeline
  )) {
    return 1;
  }
  transform_data->fft_buffer = create_shared_buffer_or_die(device, ny * nxh * 2 * sizeof(float));
  MPSGraph * const graph = [MPSGraph new];
  transform_data->graph = graph;
  // forward
  {
    MPSGraphTensor * const tensor_input = [
      graph
        placeholderWithShape:@[@(ny), @(nx)]
        dataType:MPSDataTypeFloat32
        name:@"tensor_input_forward"
    ];
    MPSGraphFFTDescriptor * const desc = [MPSGraphFFTDescriptor descriptor];
    desc.inverse = NO;
    desc.scalingMode = MPSGraphFFTScalingModeNone;
    MPSGraphTensor * const tensor_output = [
      graph
        realToHermiteanFFTWithTensor:tensor_input
        axes:@[@0, @1]
        descriptor:desc
        name:@"tensor_output_forward"
    ];
    transform_data->forward_input = tensor_input;
    transform_data->forward_output = tensor_output;
  }
  // backward
  {
    MPSGraphTensor * const tensor_input = [
      graph
        placeholderWithShape:@[@(ny), @(nxh)]
        dataType:MPSDataTypeComplexFloat32
        name:@"tensor_input_backward"
    ];
    MPSGraphFFTDescriptor * const desc = [MPSGraphFFTDescriptor descriptor];
    desc.inverse = YES;
    desc.scalingMode = MPSGraphFFTScalingModeNone;
    desc.roundToOddHermitean = NO;
    MPSGraphTensor * const tensor_output = [
      graph
        HermiteanToRealFFTWithTensor:tensor_input
        axes:@[@0, @1]
        descriptor:desc
        name:@"tensor_output_backward"
    ];
    transform_data->backward_input = tensor_input;
    transform_data->backward_output = tensor_output;
  }
  return 0;
}

int transform_plan_initialize(
    const transform_data_t * const transform_data,
    const bool is_forward,
    id<MTLBuffer> spectral,
    id<MTLBuffer> physical,
    transform_plan_t * const transform_plan
) {
  const size_t nx = transform_data->phys_nitems[0];
  const size_t ny = transform_data->phys_nitems[1];
  const size_t nxh = nx / 2 + 1;
  MPSGraphTensorData * const tensor_data_physical = [
    [MPSGraphTensorData alloc]
      initWithMTLBuffer:physical
      shape:@[@(ny), @(nx)]
      dataType:MPSDataTypeFloat32
  ];
  MPSGraphTensorData * const tensor_data_fft = [
    [MPSGraphTensorData alloc]
      initWithMTLBuffer:transform_data->fft_buffer
      shape:@[@(ny), @(nxh)]
      dataType:MPSDataTypeComplexFloat32
  ];
  transform_plan->is_forward = is_forward;
  transform_plan->spectral = spectral;
  transform_plan->physical = physical;
  // NOTE: dictionaries are autoreleased, thus retained here (released in transform_plan_finalize)
  if (is_forward) {
    transform_plan->feeds = [@{transform_data->forward_input: tensor_data_physical} retain];
    transform_plan->results = [@{transform_data->forward_output: tensor_data_fft} retain];
  } else {
    transform_plan->feeds = [@{transform_data->backward_input: tensor_data_fft} retain];
    transform_plan->results = [@{transform_data->backward_output: tensor_data_physical} retain];
  }
  // dictionaries hold the tensor data
  [tensor_data_physical release];
  [tensor_data_fft release];
  return 0;
}

int transform_plan_finalize(
    transform_plan_t * const transform_plan
) {
  [transform_plan->feeds release];
  [transform_plan->results release];
  transform_plan->feeds = nil;
  transform_plan->results = nil;
  return 0;
}

int transform_data_finalize(
    transform_data_t * const transform_data
) {
  [transform_data->pad_pipeline.pipeline_state release];
  [transform_data->clip_pipeline.pipeline_state release];
  [transform_data->fft_buffer release];
  [transform_data->graph release];
  transform_data->pad_pipeline.pipeline_state = nil;
  transform_data->clip_pipeline.pipeline_state = nil;
  transform_data->fft_buffer = nil;
  transform_data->graph = nil;
  transform_data->forward_input = nil;
  transform_data->forward_output = nil;
  transform_data->backward_input = nil;
  transform_data->backward_output = nil;
  return 0;
}

static int encode_pad(
    const transform_data_t * const transform_data,
    const transform_plan_t * const transform_plan,
    MPSCommandBuffer * const command_buffer
) {
  id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
  [encoder setComputePipelineState:transform_data->pad_pipeline.pipeline_state];
  [encoder setBuffer:transform_plan->spectral offset:0 atIndex:0];
  [encoder setBuffer:transform_data->fft_buffer offset:0 atIndex:1];
  const size_t nxh = transform_data->phys_nitems[0] / 2 + 1;
  const size_t ny = transform_data->phys_nitems[1];
  [encoder dispatchThreads:MTLSizeMake(nxh, ny, 1) threadsPerThreadgroup:transform_data->pad_pipeline.threadgroup_size];
  [encoder endEncoding];
  return 0;
}

static int encode_clip(
    const transform_data_t * const transform_data,
    const transform_plan_t * const transform_plan,
    MPSCommandBuffer * const command_buffer
) {
  id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
  [encoder setComputePipelineState:transform_data->clip_pipeline.pipeline_state];
  [encoder setBuffer:transform_data->fft_buffer offset:0 atIndex:0];
  [encoder setBuffer:transform_plan->spectral offset:0 atIndex:1];
  const size_t nkx = transform_data->spec_nitems[0];
  const size_t nky = transform_data->spec_nitems[1];
  [encoder dispatchThreads:MTLSizeMake(nkx, nky, 1) threadsPerThreadgroup:transform_data->clip_pipeline.threadgroup_size];
  [encoder endEncoding];
  return 0;
}

int transform(
    const transform_data_t * const transform_data,
    const transform_plan_t * const transform_plan,
    MPSCommandBuffer * const command_buffer
) {
  if (transform_plan->is_forward) {
    [
      transform_data->graph
        encodeToCommandBuffer:command_buffer
        feeds:transform_plan->feeds
        targetOperations:nil
        resultsDictionary:transform_plan->results
        executionDescriptor:nil
    ];
    return encode_clip(transform_data, transform_plan, command_buffer);
  } else {
    if (0 != encode_pad(transform_data, transform_plan, command_buffer)) {
      return 1;
    }
    [
      transform_data->graph
        encodeToCommandBuffer:command_buffer
        feeds:transform_plan->feeds
        targetOperations:nil
        resultsDictionary:transform_plan->results
        executionDescriptor:nil
    ];
    return 0;
  }
}
