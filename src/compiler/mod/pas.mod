TITLE Linear passive membrane

NEURON {
    SUFFIX pas
    RANGE e, g
    NONSPECIFIC_CURRENT i
}

UNITS {
    (mV) = (millivolt)
    (S) = (siemens)
    (mA) = (milliamp)
}

PARAMETER {
    e = -70 (mV)
    g = 0.001 (S/cm2) <0,1e9>
}
ASSIGNED { i (mA/cm2) v (mV) }

BREAKPOINT {
    i = (v - e) * g
}
