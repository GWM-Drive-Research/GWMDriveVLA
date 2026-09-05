# Bench2Drive runtime provenance

The score names, penalty constants, route XML schema, and CARLA sensor memory
layouts implemented in this directory are interoperable with the CARLA
Leaderboard and Bench2Drive protocols.

The CARLA Leaderboard reference implementation is copyright CARLA and is
available under the MIT License:

- https://github.com/carla-simulator/leaderboard

The CARLA ScenarioRunner reference implementation is copyright CARLA and is
available under the MIT License:

- https://github.com/carla-simulator/scenario_runner

The framework implementation in this directory uses its own package boundaries,
data classes, error handling, orchestration, and public API. CARLA simulator
binaries, maps, Python API, and benchmark data are external runtime assets and
are not redistributed here.
