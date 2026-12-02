TITLE Alpha-shaped conductance transient

NEURON {
    POINT_PROCESS AlphaSynapse
    NONSPECIFIC_CURRENT i
    RANGE onset, gmax, tau, e, i
}
UNITS {
    (mV) = (millivolt)
    (nA) = (nanoamp)
    (uS) = (microsiemens)
}
PARAMETER {
    gmax = 0 (uS) <0,1e9>
    tau = 0.1 (ms) <1e-3,1e6>
    onset = 0 (ms)
    e = 0 (mV)
}
ASSIGNED { g (uS) i (nA) v (mV) }

BREAKPOINT {
    LOCAL age
    age = (t - onset) / tau
    g = 0
    if (age >= 0 && age <= 10) {
        : Unit peak at one time constant; support ends at ten.
        g = gmax * (age * exp(1 - age))
    }
    i = (v - e) * g
}
