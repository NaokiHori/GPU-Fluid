#if !defined(COMPUTE_PIPELINE_H)
#define COMPUTE_PIPELINE_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

typedef struct {
  id<MTLComputePipelineState> pipeline_state;
  // requested at initialization and validated against the limits of the pipeline
  MTLSize threadgroup_size;
} compute_pipeline_t;

extern int compute_pipeline_initialize(
    id<MTLDevice> device,
    const char * const shader_path,
    const char * const function_name,
    const NSDictionary<NSString *, id> * const macros,
    const MTLSize threadgroup_size,
    compute_pipeline_t * const compute_pipeline
);

// upper bound of the number of SIMD groups in a threadgroup
//   (architecture dependent: 1024 threads / SIMD width of 32 in Apple GPUs)
// kernels performing reductions using SIMD groups receive this value as a macro "MAX_SIMD_GROUPS"
//   to size threadgroup memory, and should call compute_pipeline_check_simd_groups below
#define COMPUTE_PIPELINE_MAX_SIMD_GROUPS 32

// check whether the threadgroup is composed of at most COMPUTE_PIPELINE_MAX_SIMD_GROUPS SIMD groups
// to be called after the initialization by kernels which perform reductions using SIMD groups
extern int compute_pipeline_check_simd_groups(
    const char * const function_name,
    const compute_pipeline_t * const compute_pipeline
);

#endif // COMPUTE_PIPELINE_H
