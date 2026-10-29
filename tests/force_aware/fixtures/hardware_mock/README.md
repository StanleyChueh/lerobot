# MOCK ONLY — hardware-generated telemetry fixture

Produced by `tools/force_aware/make_hardware_mock.py` with hardware repository commit
`8377bbf78b206aa5928a51b5bfaaaf97a2a818a3`, using its `MotorTelemetry`, codec and
`plugins/tests/telemetry_fakes.py::FakeWire`. Python socket construction was blocked;
no robot/plugin initializer, live CAN connection or action override ran.

`session/` is actual openarm_telemetry/1 writer output (23 rows, 340 columns).
`episode.npz` contains 20 corresponding mock state/action frames and relative times.
`MOCK_ONLY.json` and the Gate 2B provenance manifest identify its origin.

The synthetic motion is perfect tracking and has no physical contact labels.
Tests use invented binary labels only to exercise fit/gradient interfaces.
Do not use this fixture to claim physical accuracy, success or timing.
