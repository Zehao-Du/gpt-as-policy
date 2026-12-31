# Initial implementation report

Status: DONE_WITH_CONCERNS (onsite behavior deliberately unverified)

New independent installable package; all changes confined to aloha_piperx/. No commits: new standalone directory, not a Git repository. No vendor/data_collection/policy_training files changed by implementer.

Components:
- controller.py:14D state machine, staged initial transition preserving gripper, separate gripper confirmation, timestamp interpolation, speed multiplier, pause/resume/reset and stale/gap handling.
- ros_backend.py: ROS2 subscriptions and command publishers, fresh actual feedback, RGB camera previews, configurable missing device startup/reuse, owned process cleanup, XYZ endpoint command helper.
- mock.py: offline backend.
- episode.py: isolated vendor HDF5 reader, follower-only targets, strict timestamps or explicit missing-time fps, bounded preview image paths.
- gui.py: first/last three-camera gallery, overlay, input confirmations, lifecycle generation cancellation, focused GUI and terminal space.
- examples.py: state/gripper/jog/hold_check; run.sh sources environments; examples/ usage; config.json; pyproject.toml; README.

Validation:
- 19 tests passed under data Python (core, HDF5, actual Tk mock GUI).
- 3 GUI tests passed under system Python (actual launcher interpreter).
- HDF5 test passed under data Python.
- Bash syntax and launcher replay --demo --help passed.
- Actual pick_cube_001/episode0 read-only:439frames, /timestamp source,14.610792875seconds.
- No real hardware control or driver enabling performed.

Boundaries:
- Real hold_verified=false and jog_verified=false. Static hold_check does not establish dynamic braking; onsite motion/hold validation required before enabling replay.
- pause freezes actual q and sends it while tick continues; not a hardware emergency stop. Lost feedback cannot supply fresh hold target.
- GUI tick33Hz nominal; interpolation reflects recording timestamp schedule, not exact original packet reproduction. No hardware velocity/acceleration guarantees, collision avoidance or automatic IK.
- jog vendor callback fixed speed50, small endpoint offset not guaranteed straight line. Explicit config gate and documentation.
- Catalog loads trajectories into memory and indexes only first/last image files; large datasets can consume memory. Inline images not supported, vendor path-index format supported.
- ROS and system Python dependencies need configured environment; sudo requiring launchers may fail noninteractively, logs identify it. No credentials read/stored.
- No policy_training integration by scope; generic adapter example included. Application calls tick continuously; not a persistent network robot service.
