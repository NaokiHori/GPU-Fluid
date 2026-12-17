#if !defined(RUNGE_KUTTA_H)
#define RUNGE_KUTTA_H

#define N_RUNGE_KUTTA_STEPS 3

typedef struct {
  float explicit_previous;
  float explicit_current;
  float implicit;
} runge_kutta_coefficient_t;

extern const runge_kutta_coefficient_t runge_kutta_coefficients[N_RUNGE_KUTTA_STEPS];

#endif // RUNGE_KUTTA_H
