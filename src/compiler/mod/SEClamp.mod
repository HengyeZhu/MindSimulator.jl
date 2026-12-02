TITLE Three-level command through a series resistance

NEURON {
    POINT_PROCESS SEClamp
    ELECTRODE_CURRENT i
    RANGE amp1, amp2, amp3, dur1, dur2, dur3, rs, vc, i
}
UNITS { (nA) = (nanoamp) (mV) = (millivolt) }
PARAMETER {
    amp1 (mV) amp2 (mV) amp3 (mV)
    dur1 (ms) dur2 (ms) <0,1e9> dur3 (ms) <0,1e9>
    rs = 1 (megohm) <1e-9,1e9>
}
ASSIGNED { v (mV) vc (mV) i (nA) tc2 (ms) tc3 (ms) on }

INITIAL {
    tc2 = dur1 + dur2
    tc3 = tc2 + dur3
    on = 0
}

BREAKPOINT {
    on = 1
    if (t < dur1) {
        vc = amp1
    } else if (t < tc2) {
        vc = amp2
    } else if (t < tc3) {
        vc = amp3
    } else {
        on = 0
        vc = 0
    }
    series_current()
    : Sample the same held command at the updated membrane voltage.
    SOLVE series_current METHOD after_cvode
}

PROCEDURE series_current() {
    i = on * (vc - v) / rs
}
