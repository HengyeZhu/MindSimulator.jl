TITLE Sodium, potassium and leak currents with Hodgkin-Huxley gating

: Hodgkin and Huxley (1952), J. Physiol. 117:500-544, doi:10.1113/jphysiol.1952.sp004764.
: Absolute-voltage / 6.3 degC convention follows the NEURON hh model (S. W. Jaslove, 1992).
NEURON {
    SUFFIX hh
    THREADSAFE
    USEION k READ ek WRITE ik
    USEION na READ ena WRITE ina
    NONSPECIFIC_CURRENT il
    RANGE gnabar, gkbar, gl, el, gk, gna
    RANGE mtau, htau, ntau, minf, hinf, ninf
}
UNITS { (mV) = (millivolt) (mA) = (milliamp) (S) = (siemens) }
PARAMETER {
    gnabar = 0.12 (S/cm2) <0,1e9>
    gkbar = 0.036 (S/cm2) <0,1e9>
    gl = 0.0003 (S/cm2) <0,1e9>
    el = -54.3 (mV)
}
STATE { m h n }
ASSIGNED {
    v (mV) celsius (degC)
    ena (mV) ek (mV)
    ina (mA/cm2) ik (mA/cm2) il (mA/cm2)
    gna (S/cm2) gk (S/cm2)
    minf hinf ninf mtau (ms) htau (ms) ntau (ms)
}

INITIAL {
    gate_kinetics(v)
    n = ninf
    m = minf
    h = hinf
}

BREAKPOINT {
    SOLVE gates METHOD cnexp
    gk = gkbar * n^4
    gna = gnabar * m^3 * h
    il = (v - el) * gl
    ik = (v - ek) * gk
    ina = (v - ena) * gna
}

DERIVATIVE gates {
    gate_kinetics(v)
    n' = (ninf - n) / ntau
    h' = (hinf - h) / htau
    m' = (minf - m) / mtau
}

FUNCTION activation_ratio(x) {
    : x/(1-exp(-x)), including the removable singularity at zero.
    if (fabs(x) < 1e-5) {
        activation_ratio = 1 + x * (0.5 + x / 12)
    } else {
        activation_ratio = x / (1 - exp(-x))
    }
}

PROCEDURE gate_kinetics(p (mV)) {
    LOCAL forward, backward, total, temperature
    UNITSOFF
    temperature = 3 ^ ((6.3 - celsius) / 10)

    forward = activation_ratio((p + 40) / 10)
    backward = 4 * exp(-(p + 65) / 18)
    total = forward + backward
    mtau = temperature / total
    minf = forward / total

    forward = 0.07 * exp(-(p + 65) / 20)
    backward = 1 / (1 + exp(-(p + 35) / 10))
    total = forward + backward
    htau = temperature / total
    hinf = forward / total

    forward = 0.1 * activation_ratio((p + 55) / 10)
    backward = 0.125 * exp(-(p + 65) / 80)
    total = forward + backward
    ntau = temperature / total
    ninf = forward / total
    UNITSON
}
