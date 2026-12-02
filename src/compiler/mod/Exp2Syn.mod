TITLE Peak-normalized difference of two synaptic decays

NEURON {
    POINT_PROCESS Exp2Syn
    NONSPECIFIC_CURRENT i
    RANGE e, g, i, tau1, tau2
}
UNITS {
    (mV) = (millivolt)
    (uS) = (microsiemens)
    (nA) = (nanoamp)
}
PARAMETER {
    e = 0 (mV)
    tau1 = 0.1 (ms) <1e-9,1e9>
    tau2 = 10 (ms) <1e-9,1e9>
}
STATE { A (uS) B (uS) }
ASSIGNED { g (uS) i (nA) v (mV) factor }

INITIAL {
    LOCAL r, separation
    r = tau1 / tau2
    if (r < 1e-9 || r > 0.9999) {
        r = min(0.9999, max(1e-9, r))
        tau1 = r * tau2
    }
    : At the peak, the fast exponential equals r times the slow one.
    separation = (tau2 - tau1) / tau2
    factor = exp(-r * log(r) / separation) / separation
    A = 0
    B = 0
}

NET_RECEIVE(weight (uS)) {
    LOCAL jump
    jump = factor * weight
    B = B + jump
    A = A + jump
}

BREAKPOINT {
    SOLVE decay METHOD cnexp
    g = B - A
    i = (v - e) * g
}

DERIVATIVE decay {
    B' = -B / tau2
    A' = -A / tau1
}
