#include "./integrate.h"

int integrate_data_initialize(
    id<MTLDevice> device,
    const domain_t * const domain,
    flow_field_t * const flow_field,
    flow_solver_t * const flow_solver,
    const double diffusivity,
    const size_t max_batch_size,
    integrate_data_t * const integrate_data
) {
  if (0 != decide_time_step_size_data_initialize(
      device,
      domain,
      max_batch_size,
      &integrate_data->decide_time_step_size_data
  )) {
    return 1;
  }
  if (0 != multiply_on_grids_data_initialize(device, domain, &integrate_data->multiply_on_grids_data)) {
    return 1;
  }
  if (0 != derivative_data_initialize(device, domain, &integrate_data->derivative_data)) {
    return 1;
  }
  if (0 != compute_right_hand_side_data_initialize(device, domain, &integrate_data->compute_right_hand_side_data)) {
    return 1;
  }
  if (0 != transform_data_initialize(
      device,
      domain->spec_nitems,
      domain->phys_nitems,
      &integrate_data->transform_data
  )) {
    return 1;
  }
  const transform_data_t * const transform_data = &integrate_data->transform_data;
  if (0 != transform_plan_initialize(transform_data, false, flow_field->ux, flow_solver->phys_ux, &integrate_data->backward_ux)) {
    return 1;
  }
  if (0 != transform_plan_initialize(transform_data, false, flow_field->uy, flow_solver->phys_uy, &integrate_data->backward_uy)) {
    return 1;
  }
  if (0 != transform_plan_initialize(transform_data, true, flow_solver->spec_uxux, flow_solver->phys_uxux, &integrate_data->forward_uxux)) {
    return 1;
  }
  if (0 != transform_plan_initialize(transform_data, true, flow_solver->spec_uxuy, flow_solver->phys_uxuy, &integrate_data->forward_uxuy)) {
    return 1;
  }
  if (0 != transform_plan_initialize(transform_data, true, flow_solver->spec_uyuy, flow_solver->phys_uyuy, &integrate_data->forward_uyuy)) {
    return 1;
  }
  if (0 != runge_kutta_initialize(device, domain, diffusivity, &integrate_data->runge_kutta_ux)) {
    return 1;
  }
  if (0 != runge_kutta_initialize(device, domain, diffusivity, &integrate_data->runge_kutta_uy)) {
    return 1;
  }
  return 0;
}

int integrate(
    const size_t batch_size,
    const domain_t * const domain,
    integrate_data_t * const integrate_data,
    id<MTLCommandQueue> queue,
    flow_field_t * const flow_field,
    flow_solver_t * const flow_solver,
    size_t * const step,
    double * const time
) {
  const transform_data_t * const transform_data = &integrate_data->transform_data;
  MPSCommandBuffer * const command_buffer = [MPSCommandBuffer commandBufferFromCommandQueue:queue];
  for (size_t batch = 0; batch < batch_size; batch++) {
    for (size_t runge_kutta_step = 0; runge_kutta_step < N_RUNGE_KUTTA_STEPS; runge_kutta_step++) {
      if (0 != transform(transform_data, &integrate_data->backward_ux, command_buffer)) {
        return 1;
      }
      if (0 != transform(transform_data, &integrate_data->backward_uy, command_buffer)) {
        return 1;
      }
      if (0 == runge_kutta_step) {
        id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
        if (0 != decide_time_step_size(
            &integrate_data->decide_time_step_size_data,
            encoder,
            flow_solver,
            batch
        )) {
          [encoder endEncoding];
          return 1;
        }
        [encoder endEncoding];
        id<MTLBuffer> mtl_buffer_dt = integrate_data->decide_time_step_size_data.mtl_buffer_dt;
        if (0 != runge_kutta_set_time_step_size(&integrate_data->runge_kutta_ux, mtl_buffer_dt)) {
          return 1;
        }
        if (0 != runge_kutta_set_time_step_size(&integrate_data->runge_kutta_uy, mtl_buffer_dt)) {
          return 1;
        }
      }
      {
        id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
        multiply_on_grids_data_t * const data = &integrate_data->multiply_on_grids_data;
        if (
            0 != multiply_on_grids(domain, data, encoder, flow_solver->phys_ux, flow_solver->phys_ux, flow_solver->phys_uxux) ||
            0 != multiply_on_grids(domain, data, encoder, flow_solver->phys_ux, flow_solver->phys_uy, flow_solver->phys_uxuy) ||
            0 != multiply_on_grids(domain, data, encoder, flow_solver->phys_uy, flow_solver->phys_uy, flow_solver->phys_uyuy)
        ) {
          [encoder endEncoding];
          return 1;
        }
        [encoder endEncoding];
      }
      if (0 != transform(transform_data, &integrate_data->forward_uxux, command_buffer)) {
        return 1;
      }
      if (0 != transform(transform_data, &integrate_data->forward_uxuy, command_buffer)) {
        return 1;
      }
      if (0 != transform(transform_data, &integrate_data->forward_uyuy, command_buffer)) {
        return 1;
      }
      {
        id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
        derivative_data_t * const derivative_data = &integrate_data->derivative_data;
        if (
            0 != compute_x_derivative(domain, derivative_data, encoder, flow_solver->spec_uxux, flow_solver->spec_duxuxdx) ||
            0 != compute_x_derivative(domain, derivative_data, encoder, flow_solver->spec_uxuy, flow_solver->spec_duxuydx) ||
            0 != compute_y_derivative(domain, derivative_data, encoder, flow_solver->spec_uxuy, flow_solver->spec_duyuxdy) ||
            0 != compute_y_derivative(domain, derivative_data, encoder, flow_solver->spec_uyuy, flow_solver->spec_duyuydy) ||
            0 != compute_right_hand_side(
                domain,
                &integrate_data->compute_right_hand_side_data,
                encoder,
                flow_solver->spec_duxuxdx,
                flow_solver->spec_duxuydx,
                flow_solver->spec_duyuxdy,
                flow_solver->spec_duyuydy,
                flow_solver->right_hand_side_ux,
                flow_solver->right_hand_side_uy
            ) ||
            0 != runge_kutta_update(&integrate_data->runge_kutta_ux, encoder, flow_solver->right_hand_side_ux, flow_field->ux) ||
            0 != runge_kutta_update(&integrate_data->runge_kutta_uy, encoder, flow_solver->right_hand_side_uy, flow_field->uy)
        ) {
          [encoder endEncoding];
          return 1;
        }
        [encoder endEncoding];
      }
    }
  }
  [command_buffer commit];
  [command_buffer waitUntilCompleted];
  if (MTLCommandBufferStatusError == command_buffer.status) {
    NSLog(@"[Command Buffer Error] %@", command_buffer.error);
    return 1;
  }
  return update_time(&integrate_data->decide_time_step_size_data, batch_size, step, time);
}
