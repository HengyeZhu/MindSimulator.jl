TITLE Event train with a deterministic period and exponential jitter

NEURON {
    ARTIFICIAL_CELL NetStim
    RANGE start, number, interval, noise
    RANDOM ranvar
    THREADSAFE
}
PARAMETER {
    start = 50 (ms)
    number = 10 <0,1e9>
    interval = 10 (ms) <1e-9,1e9>
    noise = 0 <0,1>
}
ASSIGNED { on ispike event (ms) }

FUNCTION next_gap() (ms) {
    LOCAL period
    period = interval
    if (period <= 0) { period = 0.01 (ms) }
    next_gap = period
    if (noise > 0) {
        next_gap = (1 - noise) * period + (noise * period) * random_negexp(ranvar)
    }
}

INITIAL {
    random_setseq(ranvar, 0)
    noise = min(1, max(0, noise))
    on = 0
    ispike = 0
    if (number > 0 && start >= 0) {
        on = 1
        event = max(0 (ms), start + next_gap() - interval * (1 - noise))
        net_send(event, 3)
    }
}

NET_RECEIVE(w) {
    if (flag == 1) {
        if (on) {
            ispike = ispike + 1
            net_event(t)
            : Consume the interval draw for each spike, including the last.
            event = next_gap()
            on = ispike < number
            if (on) { net_send(event, 1) }
        }
    } else if (flag == 3) {
        if (on) {
            ispike = 0
            event = 0
            net_send(0, 1)
        }
    } else if (flag == 0) {
        if (w < 0) {
            on = 0
        } else if (w > 0 && !on && number > 0) {
            on = 1
            ispike = 0
            event = next_gap() - interval * (1 - noise)
            net_send(event, 1)
        }
    }
}
