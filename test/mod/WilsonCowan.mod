NEURON { POINT_PROCESS WilsonCowan RANGE exc, inh, local_hz, afferent }
MIND { ROLE REGION EXPOSURE local_hz, afferent }
STATE { exc inh }
ASSIGNED { local_hz (Hz) afferent (Hz) }

INITIAL { exc = 0.08 inh = 0.10 local_hz = 100 (Hz)*exc }

BREAKPOINT {
    SOLVE populations METHOD euler
    local_hz = 100 (Hz) * exc
}

DERIVATIVE populations {
    LOCAL recruitment_e, recruitment_i
    recruitment_e = 1/(1 + exp(3.1 - 8*exc + 8*inh - 0.05 (/Hz)*afferent))
    recruitment_i = 1/(1 + exp(2.1 - 8*exc + 3*inh))
    exc' = ((1-exc)*recruitment_e - exc)/12 (ms)
    inh' = ((1-inh)*recruitment_i - inh)/16 (ms)
}
