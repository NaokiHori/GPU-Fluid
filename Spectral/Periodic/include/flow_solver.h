#if !defined(FLOW_SOLVER_H)
#define FLOW_SOLVER_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "domain.h"

// work arrays used to integrate the equations
typedef struct {
  // velocity (in physical domain)
  id<MTLBuffer> phys_ux;
  id<MTLBuffer> phys_uy;
  // products (in physical domain)
  id<MTLBuffer> phys_uxux;
  id<MTLBuffer> phys_uxuy;
  id<MTLBuffer> phys_uyuy;
  id<MTLBuffer> spec_uxux;
  id<MTLBuffer> spec_uxuy;
  id<MTLBuffer> spec_uyuy;
  // advection terms (in spectral domain)
  id<MTLBuffer> spec_duxuxdx;
  id<MTLBuffer> spec_duxuydx;
  id<MTLBuffer> spec_duyuxdy;
  id<MTLBuffer> spec_duyuydy;
  // projected right-hand sides (in spectral domain)
  id<MTLBuffer> right_hand_side_ux;
  id<MTLBuffer> right_hand_side_uy;
} flow_solver_t;

extern int flow_solver_initialize(
    id<MTLDevice> device,
    const domain_t * const domain,
    flow_solver_t * const flow_solver
);

#endif // FLOW_SOLVER_H
