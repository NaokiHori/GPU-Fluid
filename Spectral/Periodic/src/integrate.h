#if !defined(INTEGRATE_H)
#define INTEGRATE_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "compute_pipeline.h"
#include "domain.h"
#include "flow_field.h"
#include "flow_solver.h"
#include "runge_kutta.h"
#include "transform.h"
#include "./integrate/compute_right_hand_side.h"
#include "./integrate/decide_time_step_size.h"
#include "./integrate/derivative.h"
#include "./integrate/multiply_on_grids.h"

typedef struct {
  decide_time_step_size_data_t decide_time_step_size_data;
  multiply_on_grids_data_t multiply_on_grids_data;
  derivative_data_t derivative_data;
  compute_right_hand_side_data_t compute_right_hand_side_data;
  // FFT of the same size as the physical grid, shared by all transforms
  transform_data_t transform_data;
  transform_plan_t backward_ux;
  transform_plan_t backward_uy;
  transform_plan_t forward_uxux;
  transform_plan_t forward_uxuy;
  transform_plan_t forward_uyuy;
  // time integration (with integrating factor)
  runge_kutta_t runge_kutta_ux;
  runge_kutta_t runge_kutta_uy;
} integrate_data_t;

extern int integrate_data_initialize(
    id<MTLDevice> device,
    const domain_t * const domain,
    flow_field_t * const flow_field,
    flow_solver_t * const flow_solver,
    const double diffusivity,
    const size_t max_batch_size,
    integrate_data_t * const integrate_data
);

extern int integrate(
    const size_t batch_size,
    const domain_t * const domain,
    integrate_data_t * const integrate_data,
    id<MTLCommandQueue> queue,
    flow_field_t * const flow_field,
    flow_solver_t * const flow_solver,
    size_t * const step,
    double * const time
);

#endif // INTEGRATE_H
