#include "flow_solver.h"
#include "shared_buffer.h"

int flow_solver_initialize(
    id<MTLDevice> device,
    const domain_t * const domain,
    flow_solver_t * const flow_solver
) {
  const size_t nx = domain->phys_nitems[0];
  const size_t ny = domain->phys_nitems[1];
  const size_t nkx = domain->spec_nitems[0];
  const size_t nky = domain->spec_nitems[1];
  const size_t phys_size = ny * nx * sizeof(float);
  const size_t spec_size = nky * nkx * 2 * sizeof(float);
  flow_solver->phys_ux = create_shared_buffer_or_die(device, phys_size);
  flow_solver->phys_uy = create_shared_buffer_or_die(device, phys_size);
  flow_solver->phys_uxux = create_shared_buffer_or_die(device, phys_size);
  flow_solver->phys_uxuy = create_shared_buffer_or_die(device, phys_size);
  flow_solver->phys_uyuy = create_shared_buffer_or_die(device, phys_size);
  flow_solver->spec_uxux = create_shared_buffer_or_die(device, spec_size);
  flow_solver->spec_uxuy = create_shared_buffer_or_die(device, spec_size);
  flow_solver->spec_uyuy = create_shared_buffer_or_die(device, spec_size);
  flow_solver->spec_duxuxdx = create_shared_buffer_or_die(device, spec_size);
  flow_solver->spec_duxuydx = create_shared_buffer_or_die(device, spec_size);
  flow_solver->spec_duyuxdy = create_shared_buffer_or_die(device, spec_size);
  flow_solver->spec_duyuydy = create_shared_buffer_or_die(device, spec_size);
  flow_solver->right_hand_side_ux = create_shared_buffer_or_die(device, spec_size);
  flow_solver->right_hand_side_uy = create_shared_buffer_or_die(device, spec_size);
  return 0;
}
