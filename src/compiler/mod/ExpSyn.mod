TITLE Single exponential synaptic conductance

NEURON {
    POINT_PROCESS ExpSyn
    NONSPECIFIC_CURRENT i
    RANGE e, tau, i
}
UNITS {
    (mV) = (millivolt)
    (uS) = (microsiemens)
    (nA) = (nanoamp)
}
PARAMETER { e = 0 (mV) tau = 0.1 (ms) <1e-9,1e9> }
ASSIGNED { i (nA) v (mV) }
STATE { g (uS) }

BREAKPOINT {
    SOLVE decay METHOD cnexp
    i = (v - e) * g
}

NET_RECEIVE(weight (uS)) {
    g = weight + g
}

INITIAL { g = 0 }

DERIVATIVE decay {
    g' = -g / tau
}
