# %% Inspect the measured state and all cameras.
initial = robot.state()
print(initial)
robot.look("all", grid=True)
# %% Verify that the kernel retains variables. Plan only.
print(initial.right)
print(robot.goto("right", by=(0, 0, 0), dry_run=True))
