#if !defined(DOMAIN_H)
#define DOMAIN_H

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <stddef.h>

#define NDIMS 2

typedef struct {
  double lengths[NDIMS];
  // dof in physical space (specified by the user)
  size_t phys_nitems[NDIMS];
  // dof in spectral space, determined to be free from aliasing errors (3/2)
  size_t spec_nitems[NDIMS];
} domain_t;

extern int domain_initialize(
    domain_t * const domain
);

#endif // DOMAIN_H
