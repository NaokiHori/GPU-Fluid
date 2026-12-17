#include "compute_pipeline.h"

// check whether the requested threadgroup size can be used with the pipeline
static int validate_threadgroup_size(
    const char * const function_name,
    id<MTLComputePipelineState> pipeline_state,
    const MTLSize threadgroup_size
) {
  const NSUInteger total = threadgroup_size.width * threadgroup_size.height * threadgroup_size.depth;
  const NSUInteger max_total = pipeline_state.maxTotalThreadsPerThreadgroup;
  const NSUInteger simd_width = pipeline_state.threadExecutionWidth;
  if (0 == total || max_total < total) {
    NSLog(
        @"[Threadgroup Error] %s: requested (%lu, %lu, %lu) is invalid (total %lu, limit %lu)",
        function_name,
        (unsigned long)threadgroup_size.width,
        (unsigned long)threadgroup_size.height,
        (unsigned long)threadgroup_size.depth,
        (unsigned long)total,
        (unsigned long)max_total
    );
    return 1;
  }
  if (0 != total % simd_width) {
    // not an error, but some lanes of a SIMD group are left idle
    NSLog(
        @"[Threadgroup Warning] %s: total %lu is not a multiple of the SIMD width %lu",
        function_name,
        (unsigned long)total,
        (unsigned long)simd_width
    );
  }
  return 0;
}

int compute_pipeline_initialize(
    id<MTLDevice> device,
    const char * const shader_path,
    const char * const function_name,
    NSDictionary<NSString *, id> * const macros,
    const MTLSize threadgroup_size,
    compute_pipeline_t * const compute_pipeline
) {
  NSCAssert(macros != nil, @"Macros dictionary must not be nil.");
  NSCAssert(macros[@"NX"] != nil, @"Compilation Error: Required macro 'NX' is missing in dictionary.");
  NSCAssert(macros[@"NY"] != nil, @"Compilation Error: Required macro 'NY' is missing in dictionary.");
  NSError * error = nil;
  NSString * source_str = [
    NSString stringWithContentsOfFile:[NSString stringWithUTF8String:shader_path]
    encoding:NSUTF8StringEncoding
    error:&error
  ];
  if (nil == source_str) {
    NSLog(@"[Error] Failed to load shader file '%s': %@", shader_path, [error localizedDescription]);
    return 1;
  }
  MTLCompileOptions * const options = [MTLCompileOptions new];
  options.preprocessorMacros = macros;
  id<MTLLibrary> lib = [device newLibraryWithSource:source_str options:options error:&error];
  if (nil == lib) {
    NSLog(@"[Shader Error] %@", [error localizedDescription]);
    return 1;
  }
  id<MTLFunction> func = [lib newFunctionWithName:[NSString stringWithUTF8String:function_name]];
  if (nil == func) {
    NSLog(@"[Function Error] Cannot find function: %s", function_name);
    return 1;
  }
  compute_pipeline->pipeline_state = [device newComputePipelineStateWithFunction:func error:&error];
  if (nil == compute_pipeline->pipeline_state) {
    NSLog(@"[Pipeline Error] %@", [error localizedDescription]);
    return 1;
  }
  if (0 != validate_threadgroup_size(
      function_name,
      compute_pipeline->pipeline_state,
      threadgroup_size
  )) {
    return 1;
  }
  compute_pipeline->threadgroup_size = threadgroup_size;
  return 0;
}

int compute_pipeline_check_simd_groups(
    const char * const function_name,
    const compute_pipeline_t * const compute_pipeline
) {
  const NSUInteger max_simd_groups = COMPUTE_PIPELINE_MAX_SIMD_GROUPS;
  const MTLSize size = compute_pipeline->threadgroup_size;
  const NSUInteger total = size.width * size.height * size.depth;
  const NSUInteger simd_width = compute_pipeline->pipeline_state.threadExecutionWidth;
  const NSUInteger num_simd_groups = (total + simd_width - 1) / simd_width;
  if (max_simd_groups < num_simd_groups) {
    NSLog(
        @"[Threadgroup Error] %s: %lu SIMD groups (%lu threads / width %lu) exceed the limit %lu",
        function_name,
        (unsigned long)num_simd_groups,
        (unsigned long)total,
        (unsigned long)simd_width,
        (unsigned long)max_simd_groups
    );
    return 1;
  }
  return 0;
}
