<p align="center">
  <img src="https://github.com/user-attachments/assets/a24961f9-10a7-4d08-953a-24a38e5a9612" alt="MindSimulator logo" height="256">
</p>

## Overview

MIND is designed for GPU-native simulation of Multiscale Integrative Neuronal Dynamics. Centered on regions of interest (ROIs), MIND couples neurons with neural mass models (NMMs). ROIs can be simulated at different scales, with dynamics expressed in a unified modeling framework built on extensions to [NMODL](https://www.neuronsimulator.org/en/latest/nmodl/NMODL_language.html).

## Installation

Install MindSimulator from Julia's General registry.

```sh
julia -e 'using Pkg; Pkg.add("MindSimulator")'
```

Run the package tests to verify the installation.

```sh
julia -e 'using Pkg; Pkg.test("MindSimulator")'
```

## Documentation

The [documentation](https://mindsimulator.si/docs/) is under active development.
