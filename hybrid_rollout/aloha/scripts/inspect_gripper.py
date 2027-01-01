# %% Query every connected gripper without camera access or movement.
geometry = robot.gripper_geometry('both')
for side, arm in geometry['arms'].items():
    print(side, arm)
print(geometry['warnings'])
# %% Project the same model onto the fixed front view, attaching one image.
geometry = robot.gripper_geometry('both', cams='head', render=True)
print(geometry['sample_id'], geometry['views'])
