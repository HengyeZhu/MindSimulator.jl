NEURON {
    ARTIFICIAL_CELL RateDrive
    RANGE incoming, gain, tonic
    RANDOM stream
}
MIND { ROLE MACRO2MICRO READ_SOURCE efferent_hz AS incoming }
PARAMETER { gain = 1 tonic = 0 (Hz) refractory = 2 (ms) }
ASSIGNED { incoming (Hz) t (ms) stop_time (ms) available (ms) }

INITIAL { available = 0 }

NET_RECEIVE(w) {
    LOCAL hz, cursor
    if (flag == 0) {
        hz = tonic + gain*incoming
        cursor = max(t, available)
        while (hz > 0 && cursor < stop_time) {
            cursor = cursor + (1000)*random_negexp(stream)/hz
            if (cursor < stop_time) {
                net_send(cursor - t, 1)
                available = cursor + refractory
                cursor = available
            }
        }
    } else if (flag == 1) {
        net_event(t)
    }
}
