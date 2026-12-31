# HexaShell integration

The source subset in this directory comes from the local HexaShell checkout at commit
`075be3a678183182bee64213627a3c8d5b90d161` (1.5.0). See [LICENSE](LICENSE),
[NOTICE](NOTICE) and [THIRD_PARTY_VERSIONS.md](THIRD_PARTY_VERSIONS.md).

The ALOHA integration uses the PiPER-X session, host, worker proxy, geometry, vision,
conversation, compaction, recording and episode loop. It excludes unrelated benchmarks.
The six files in [agentic/prompts](../../agentic/prompts/) are adapted from
`prompts/urai` to describe the SDK, right-only hardware and calibrated views.

Local changes are marked in the source. The episode accepts a Codex gateway.
The kernel closes the parent log descriptor after spawning, uses the Linux O_PATH
constant on Python builds that omit it, and requires both OS sandbox protections.
The host and worker must import the same package under the name `hexashell` for wire types.

The local real/aloha_proxy.py supplies SDK-specific help strings to the worker. The Franka proxy and session definitions support the upstream cross-robot interface test. The original URAI prompts remain under prompts/urai for regression tests.
