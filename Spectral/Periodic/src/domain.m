#include "domain.h"

int domain_initialize(
    domain_t * const domain
) {
  const double lengths[NDIMS] = {1., 1.};
  // dof in physical space
  const size_t phys_nitems[NDIMS] = {1024, 1024};
  for (size_t dim = 0; dim < NDIMS; dim++) {
    if (0 != phys_nitems[dim] % 2) {
      NSLog(@"[Domain Error] the number of physical grid points should be even: %zu (dimension %zu)", phys_nitems[dim], dim);
      return 1;
    }
    if (phys_nitems[dim] < 4) {
      NSLog(@"[Domain Error] too few physical grid points: %zu (dimension %zu)", phys_nitems[dim], dim);
      return 1;
    }
    domain->lengths[dim] = lengths[dim];
    domain->phys_nitems[dim] = phys_nitems[dim];
  }
  // dof in spectral space: largest retained wavenumber index is (n - 1) / 3 (3/2 rule)
  domain->spec_nitems[0] = (phys_nitems[0] - 1) / 3 + 1;
  domain->spec_nitems[1] = 2 * ((phys_nitems[1] - 1) / 3) + 1;
  return 0;
}
