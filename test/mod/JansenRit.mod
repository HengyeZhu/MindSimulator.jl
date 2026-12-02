NEURON {
    POINT_PROCESS JansenRit
    RANGE psp, efferent_hz, background
    RANDOM noise
}
MIND { ROLE REGION EXPOSURE efferent_hz }
PARAMETER {
    A = 3.25 (mV)  B = 22 (mV)
    a = 0.1 (/ms)  b = 0.05 (/ms)
    C1 = 135  C2 = 108  C3 = 33.75  C4 = 33.75
    background_tau = 12 (ms)  background_sd = 0.004 (/ms)
}
STATE { pyramidal (mV) excitation (mV) inhibition (mV) dp (mV/ms) de (mV/ms) di (mV/ms) }
ASSIGNED { t (ms) dt (ms) psp (mV) efferent_hz (Hz) background (/ms) decay innovation (/ms) }

INITIAL {
    background = 0
    decay = exp(-dt/background_tau)
    innovation = background_sd * sqrt(1 - decay*decay)
    pyramidal = 0.010057
    excitation = 4.138708
    inhibition = 2.993257
    dp = 0
    de = 0
    di = 0
    psp = excitation - inhibition
    efferent_hz = (1000) * firing(psp)
}

FUNCTION firing(voltage (mV)) (/ms) {
    firing = 0.005 (/ms) / (1 + exp(0.56 (/mV) * (6 (mV) - voltage)))
}

BREAKPOINT {
    SOLVE column METHOD euler
    background = decay*background + innovation*random_normal(noise)
    psp = excitation - inhibition
    efferent_hz = (1000) * firing(psp)
}

DERIVATIVE column {
    LOCAL stimulus
    stimulus = 0.09 (/ms) + background + 0.18 (/ms) * exp(-0.5*((t-140 (ms))/9 (ms))^2) + 0.10 (/ms) * exp(-0.5*((t-376 (ms))/21 (ms))^2)
    pyramidal' = dp
    excitation' = de
    inhibition' = di
    dp' = A*a*firing(excitation - inhibition) - 2*a*dp - a*a*pyramidal
    de' = A*a*(stimulus + C2*firing(C1*pyramidal)) - 2*a*de - a*a*excitation
    di' = B*b*C4*firing(C3*pyramidal) - 2*b*di - b*b*inhibition
}
