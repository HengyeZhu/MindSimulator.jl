NEURON { POINT_PROCESS SpikeRate RANGE local_hz, cells, tau }
MIND { ROLE MICRO2MACRO WRITE_TARGET local_hz }
PARAMETER { cells = 1 tau = 12 (ms) }
STATE { filtered (Hz) }
ASSIGNED { local_hz (Hz) }

INITIAL { filtered = 0 local_hz = 0 }
BREAKPOINT { SOLVE decay METHOD cnexp local_hz = filtered }
DERIVATIVE decay { filtered' = -filtered/tau }
NET_RECEIVE(w) { filtered = filtered + (1000)/(cells*tau) }
