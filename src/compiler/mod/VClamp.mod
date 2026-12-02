TITLE Backward-Euler three-stage amplifier clamp

NEURON {
    POINT_PROCESS VClamp
    ELECTRODE_CURRENT i
    RANGE amp, dur, gain, fac, tau1, tau2, rstim, i, e0, vi0, vo0
}
UNITS { (nA) = (nanoamp) (mV) = (millivolt) }
PARAMETER {
    amp[3] (mV)
    dur[3] (ms) <0,1e9>
    gain = 1e5 <0,1e9>
    fac = 0 <1,10>
    tau1 = 0.001 (ms) <0,1e9>
    tau2 = 0 (ms) <0,1e9>
    rstim = 1 (megohm) <1e-9,1e9>
    e0 (mV) vi0 (mV) vo0 (mV)
}
ASSIGNED { stim (mV) tc (ms) i (nA) v (mV) dt (ms) }
STATE { e (mV) vi (mV) vo (mV) }

INITIAL {
    vi = v
    vo = v
    e = 0
    vi0 = v
    vo0 = v
    e0 = 0
}

BREAKPOINT {
    tc = dur[0]
    if (t < tc) {
        stim = amp[0]
    } else {
        tc = tc + dur[1]
        if (t < tc) {
            stim = amp[1]
        } else {
            tc = tc + dur[2]
            stim = amp[2]
        }
    }
    : Keep the chosen command active through the end-of-step current evaluation.
    if (t < tc) { tc = tc + 100 (ms) }
    amplifier()
    SOLVE commit METHOD after_cvode
}

PROCEDURE amplifier() {
    LOCAL outgain, memory, span, measured, denom
    if (t <= tc) {
        : vo = memory - outgain*e; vi = v + fac*(vo-v).
        outgain = gain * (dt / (dt + tau2))
        memory = vo0 * (tau2 / (dt + tau2))
        span = dt + tau1
        measured = (1 - fac) * v + fac * memory
        denom = dt + span * (1 + fac * outgain)
        e = (span * measured - dt * stim - tau1 * (vi0 - e0)) / denom
        vo = memory - outgain * e
        vi = v + fac * (vo - v)
        i = (vo - v) / rstim
    } else {
        i = 0
        e0 = 0
        vo0 = 0
    }
}

PROCEDURE commit() {
    amplifier()
    e0 = e
    vi0 = vi
    vo0 = vo
}
