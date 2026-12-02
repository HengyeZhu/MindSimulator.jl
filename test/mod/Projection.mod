NEURON { POINT_PROCESS Projection RANGE incoming, afferent, weight }
MIND { ROLE MACRO2MACRO READ_SOURCE local_hz AS incoming WRITE_TARGET afferent }
ASSIGNED { incoming (Hz) afferent (Hz) weight }
BREAKPOINT { afferent = weight * incoming }
