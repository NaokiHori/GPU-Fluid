#if !defined(VISUALIZE_H)
#define VISUALIZE_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <stddef.h>
#include "compute_pipeline.h"
#include "domain.h"
#include "flow_field.h"
#include "transform.h"

typedef struct {
  compute_pipeline_t vorticity_pipeline;
  compute_pipeline_t colormap_pipeline;
  size_t width;
  size_t height;
  size_t spec_nitems[NDIMS];
  // vorticity in the spectral space (complex)
  id<MTLBuffer> mtl_buffer_vorticity;
  // transform from the spectral space to the image (the number of pixels is the size of the FFT)
  transform_data_t transform_data;
  transform_plan_t transform_plan;
  // vorticity on pixels (float)
  id<MTLBuffer> mtl_buffer_vorticity_image;
  // ppm buffer (RGB)
  id<MTLBuffer> mtl_buffer_image;
} visualize_data_t;

extern int visualize_data_initialize(
    id<MTLDevice> device,
    const domain_t * const domain,
    const size_t width,
    const size_t height,
    visualize_data_t * const visualize_data
);

extern int visualize(
    id<MTLCommandQueue> queue,
    visualize_data_t * const visualize_data,
    const size_t index,
    const flow_field_t * const flow_field
);

#endif // VISUALIZE_H
