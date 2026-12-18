#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include "flow_field.h"
#include "parameter.h"
#include "shared_buffer.h"
#include "transform.h"

typedef enum {
  INITIAL_CONDITION_TWO_GAUSSIAN_VORTICES,
  INITIAL_CONDITION_TAYLOR_GREEN,
  INITIAL_CONDITION_DECAYING_VORTICES,
} initial_condition_t;

static const initial_condition_t initial_condition = INITIAL_CONDITION_DECAYING_VORTICES;

// vorticity d uy / dx - d ux / dy, whose origin is the center of the domain
typedef double (* vorticity_t)(
    const domain_t * const domain,
    const void * const parameters,
    const double x,
    const double y
);

// two Gaussian vortices (https://basilisk.fr/src/test/stream.c)
static double vorticity_two_gaussian_vortices(
    const domain_t * const domain,
    const void * const parameters,
    const double x,
    const double y
) {
  (void)parameters;
  const double l = fmin(domain->lengths[0], domain->lengths[1]);
  const double variance = 1e-3;
  const double centers[2] = {- 0.1 * l, + 0.1 * l};
  const double weights[2] = {0.5, 0.5};
  double vorticity = 0.;
  for (size_t m = 0; m < 2; m++) {
    const double r_square = (x - centers[m]) * (x - centers[m]) + y * y;
    vorticity -= weights[m] / sqrt(2. * PI * variance) * exp(- 0.5 * r_square / variance);
  }
  return vorticity;
}

// Taylor-Green vortex
static double vorticity_taylor_green(
    const domain_t * const domain,
    const void * const parameters,
    const double x,
    const double y
) {
  (void)parameters;
  const double a = 2. * PI / domain->lengths[0];
  const double b = 2. * PI / domain->lengths[1];
  return - (a * a + b * b) * sin(a * x) * sin(b * y) / b;
}

// superposition of Taylor-Green-like modes with random phases in a band of wavenumbers
#define DECAYING_VORTICES_KMAX 16
#define DECAYING_VORTICES_NMODES_MAX (DECAYING_VORTICES_KMAX * DECAYING_VORTICES_KMAX)

typedef struct {
  size_t nmodes;
  struct {
    double kx;
    double ky;
    double amplitude;
    double phase_x;
    double phase_y;
  } modes[DECAYING_VORTICES_NMODES_MAX];
} decaying_vortices_t;

static int init_decaying_vortices(
    const domain_t * const domain,
    decaying_vortices_t * const decaying_vortices
) {
  const double wavenumber_min = 4.;
  const double wavenumber_max = DECAYING_VORTICES_KMAX;
  const double energy_spectrum_slope = 3.;
  const double rms_velocity = 0.1;
  const double a = 2. * PI / domain->lengths[0];
  const double b = 2. * PI / domain->lengths[1];
  if (domain->spec_nitems[0] <= DECAYING_VORTICES_KMAX || (domain->spec_nitems[1] - 1) / 2 < DECAYING_VORTICES_KMAX) {
    NSLog(@"[Flow Field Error] too few modes to impose the initial condition");
    return 1;
  }
  double energy = 0.;
  decaying_vortices->nmodes = 0;
  for (size_t m = 1; m <= DECAYING_VORTICES_KMAX; m++) {
    for (size_t n = 1; n <= DECAYING_VORTICES_KMAX; n++) {
      const double radius = sqrt((double)(m * m + n * n));
      if (radius < wavenumber_min || wavenumber_max < radius) {
        continue;
      }
      const double kx = (double)m * a;
      const double ky = (double)n * b;
      const double k = sqrt(kx * kx + ky * ky);
      // energy per mode: k^{-(slope + 1)}, since the number of modes in a shell is proportional to k
      const double amplitude = pow(k, 0.5 * (1. - energy_spectrum_slope));
      const size_t index = decaying_vortices->nmodes;
      decaying_vortices->modes[index].kx = kx;
      decaying_vortices->modes[index].ky = ky;
      decaying_vortices->modes[index].amplitude = amplitude;
      decaying_vortices->modes[index].phase_x = 2. * PI * rand() / ((double)RAND_MAX + 1.);
      decaying_vortices->modes[index].phase_y = 2. * PI * rand() / ((double)RAND_MAX + 1.);
      energy += 0.5 * pow(0.5 * amplitude / k, 2.);
      decaying_vortices->nmodes += 1;
    }
  }
  if (0 == decaying_vortices->nmodes) {
    NSLog(@"[Flow Field Error] no modes in the specified band");
    return 1;
  }
  const double factor = rms_velocity / sqrt(energy);
  for (size_t index = 0; index < decaying_vortices->nmodes; index++) {
    decaying_vortices->modes[index].amplitude *= factor;
  }
  return 0;
}

static double vorticity_decaying_vortices(
    const domain_t * const domain,
    const void * const parameters,
    const double x,
    const double y
) {
  (void)domain;
  const decaying_vortices_t * const decaying_vortices = parameters;
  double vorticity = 0.;
  for (size_t index = 0; index < decaying_vortices->nmodes; index++) {
    vorticity += decaying_vortices->modes[index].amplitude
      * cos(decaying_vortices->modes[index].kx * x + decaying_vortices->modes[index].phase_x)
      * cos(decaying_vortices->modes[index].ky * y + decaying_vortices->modes[index].phase_y);
  }
  return vorticity;
}

static int fill_vorticity(
    const domain_t * const domain,
    const vorticity_t vorticity,
    const void * const parameters,
    float * const phys_vorticity
) {
  const size_t nx = domain->phys_nitems[0];
  const size_t ny = domain->phys_nitems[1];
  for (size_t j = 0; j < ny; j++) {
    const double y = domain->lengths[1] * ((double)j / (double)ny - 0.5);
    for (size_t i = 0; i < nx; i++) {
      const double x = domain->lengths[0] * ((double)i / (double)nx - 0.5);
      phys_vorticity[j * nx + i] = (float)vorticity(domain, parameters, x, y);
    }
  }
  return 0;
}

// solenoidal velocity from vorticity in the spectral space (zero mean)
//   ux = + i ky w / k^2
//   uy = - i kx w / k^2
static int compute_velocity(
    const domain_t * const domain,
    const float * const vorticity,
    float * const ux,
    float * const uy
) {
  const size_t nkx = domain->spec_nitems[0];
  const size_t nky = domain->spec_nitems[1];
  const size_t ky_max = (nky - 1) / 2;
  for (size_t j = 0; j < nky; j++) {
    const double ky = 2. * PI / domain->lengths[1] * (j <= ky_max ? (double)j : (double)j - (double)nky);
    for (size_t i = 0; i < nkx; i++) {
      const double kx = 2. * PI / domain->lengths[0] * (double)i;
      const double k_square = kx * kx + ky * ky;
      if (0. == k_square) {
        continue;
      }
      const size_t n = j * nkx + i;
      const double w_re = vorticity[2 * n + 0] / k_square;
      const double w_im = vorticity[2 * n + 1] / k_square;
      ux[2 * n + 0] = (float)(- ky * w_im);
      ux[2 * n + 1] = (float)(+ ky * w_re);
      uy[2 * n + 0] = (float)(+ kx * w_im);
      uy[2 * n + 1] = (float)(- kx * w_re);
    }
  }
  return 0;
}

int flow_field_initialize(
    id<MTLDevice> device,
    id<MTLCommandQueue> queue,
    const domain_t * const domain,
    flow_field_t * const flow_field
) {
  vorticity_t vorticity = NULL;
  const void * parameters = NULL;
  decaying_vortices_t decaying_vortices = {0};
  switch (initial_condition) {
    case INITIAL_CONDITION_TWO_GAUSSIAN_VORTICES:
      vorticity = vorticity_two_gaussian_vortices;
      break;
    case INITIAL_CONDITION_TAYLOR_GREEN:
      vorticity = vorticity_taylor_green;
      break;
    case INITIAL_CONDITION_DECAYING_VORTICES:
      if (0 != init_decaying_vortices(domain, &decaying_vortices)) {
        return 1;
      }
      vorticity = vorticity_decaying_vortices;
      parameters = &decaying_vortices;
      break;
  }
  if (NULL == vorticity) {
    NSLog(@"[Flow Field Error] unknown initial condition");
    return 1;
  }
  const size_t nkx = domain->spec_nitems[0];
  const size_t nky = domain->spec_nitems[1];
  const size_t nx = domain->phys_nitems[0];
  const size_t ny = domain->phys_nitems[1];
  flow_field->ux = create_shared_buffer_or_die(device, nky * nkx * 2 * sizeof(float));
  flow_field->uy = create_shared_buffer_or_die(device, nky * nkx * 2 * sizeof(float));
  int error_code = 0;
  @autoreleasepool {
    id<MTLBuffer> phys_vorticity = create_shared_buffer_or_die(device, ny * nx * sizeof(float));
    id<MTLBuffer> spec_vorticity = create_shared_buffer_or_die(device, nky * nkx * 2 * sizeof(float));
    fill_vorticity(domain, vorticity, parameters, [phys_vorticity contents]);
    transform_data_t transform_data = {0};
    transform_plan_t transform_plan = {0};
    if (
        0 == transform_data_initialize(device, domain->spec_nitems, domain->phys_nitems, &transform_data)
        && 0 == transform_plan_initialize(&transform_data, true, spec_vorticity, phys_vorticity, &transform_plan)
    ) {
      MPSCommandBuffer * const command_buffer = [MPSCommandBuffer commandBufferFromCommandQueue:queue];
      if (0 != transform(&transform_data, &transform_plan, command_buffer)) {
        error_code = 1;
      }
      [command_buffer commit];
      [command_buffer waitUntilCompleted];
      if (MTLCommandBufferStatusError == command_buffer.status) {
        NSLog(@"[Command Buffer Error] %@", command_buffer.error);
        error_code = 1;
      }
    } else {
      error_code = 1;
    }
    if (0 == error_code) {
      compute_velocity(domain, [spec_vorticity contents], [flow_field->ux contents], [flow_field->uy contents]);
    }
    transform_plan_finalize(&transform_plan);
    transform_data_finalize(&transform_data);
    [phys_vorticity release];
    [spec_vorticity release];
  }
  return error_code;
}
