# Limitations

## Synthetic data

The dataset is synthetic. It is useful for reproducible experimentation, but it does not represent a measured production network, a specific cloud provider, or a validated routing protocol implementation.

## Simplified convergence model

The convergence-time calculation is a transparent scenario-level approximation. It is not a packet-level simulator, a control-plane emulator, or a replacement for tools such as Mininet, ns-3, or vendor-specific lab environments.

## Limited topology realism

The generator includes size, density, redundancy, utilization, and failure-locality features. It does not fully model spine-leaf routing policies, ECMP behavior, BGP timers, route dampening, traffic engineering, or device-specific behavior.

## Model scope

The model predicts a binary risk label derived from the synthetic convergence-time threshold. It should be interpreted as a demonstration of research implementation ability, not as an operational alarm system.

## Evaluation scope

The default evaluation uses a single stratified train/test split. Future work should include cross-validation, distribution-shift testing, and validation against public or lab-generated network traces.
