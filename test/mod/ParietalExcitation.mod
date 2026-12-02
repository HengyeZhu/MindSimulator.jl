NEURON { POINT_PROCESS ParietalExcitation POINTER inhibitory_hz RANGE exc, efferent_hz, afferent }
MIND { ROLE REGION EXPOSURE efferent_hz, afferent }
STATE { exc }
ASSIGNED { efferent_hz (Hz) afferent (Hz) inhibitory_hz (Hz) }

INITIAL { exc = 0.08 efferent_hz = 100 (Hz)*exc }

BREAKPOINT {
    SOLVE excitation METHOD euler
    efferent_hz = 100 (Hz) * exc
}

DERIVATIVE excitation {
    LOCAL recruitment
    recruitment = 1/(1 + exp(2.55 - 6*exc + 8*(inhibitory_hz/100 (Hz)) - 0.12 (/Hz)*afferent))
    exc' = ((1-exc)*recruitment - exc)/13 (ms)
}
