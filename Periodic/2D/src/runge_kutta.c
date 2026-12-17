#include "runge_kutta.h"

const runge_kutta_coefficient_t runge_kutta_coefficients[N_RUNGE_KUTTA_STEPS] = {
  {
    .explicit_previous = 0. / 60.,
    .explicit_current = 32. / 60.,
    .implicit = 32. / 60.,
  },
  {
    .explicit_previous = - 17. / 60.,
    .explicit_current = 25. / 60.,
    .implicit = 8. / 60.,
  },
  {
    .explicit_previous = - 25. / 60.,
    .explicit_current = 45. / 60.,
    .implicit = 20. / 60.,
  },
};

