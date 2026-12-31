# %% Read both arms and images without enabling either arm.
initial = robot.state()
print(initial)
robot.look("all", grid=True)
# %% Preview each arm at its measured pose in the shared right-base world.
print(robot.goto("left", by=(0, 0, 0), dry_run=True))
print(robot.goto("right", by=(0, 0, 0), dry_run=True))
# %% Print the camera geometry. No movement or model request.
print(robot.camera("head"))
print(robot.camera("left_wrist"))
print(robot.camera("right_wrist"))
