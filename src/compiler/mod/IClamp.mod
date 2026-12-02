TITLE Rectangular current command

NEURON {
    POINT_PROCESS IClamp
    ELECTRODE_CURRENT i
    RANGE amp, del, dur, i
}
UNITS { (nA) = (nanoamp) }
PARAMETER {
    amp = 0 (nA)
    del = 0 (ms)
    dur = 0 (ms) <0,1e9>
}
ASSIGNED { i (nA) }

INITIAL { i = 0 }

BREAKPOINT {
    : The left edge belongs to the pulse, the right edge to the next interval.
    i = amp * (t >= del && t < del + dur)
}
