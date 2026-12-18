#if !defined(FLOW_FIELD_H)
#define FLOW_FIELD_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "domain.h"

typedef struct {
  // velocity in the spectral space (Fourier coefficients), complex arrays (float2)
  id<MTLBuffer> ux;
  id<MTLBuffer> uy;
} flow_field_t;

extern int flow_field_initialize(
    id<MTLDevice> device,
    id<MTLCommandQueue> queue,
    const domain_t * const domain,
    flow_field_t * const flow_field
);

#endif // FLOW_FIELD_H
