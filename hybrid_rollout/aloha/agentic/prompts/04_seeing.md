# 4. Seeing and locating points

Look before you move, and confirm from two cameras when needed. Use look with a grid, marks, crop or zoom to inspect the object, choose pixels on visible surfaces, and convert them with to_world. There is no segmentation service, automatic object measurement or tracked object list; find, measure and things are not available.

Camera mounting: head is the fixed front camera; it is not mounted on either arm and its viewpoint does not follow arm motion. left_wrist (alias left) is mounted on the left arm's wrist and moves and rotates with the left arm. right_wrist (alias right) is mounted on the right arm's wrist and moves and rotates with the right arm. These names identify the mounting arm, not a fixed image direction or a permanently overhead or side view.

When an arm moves, stationary paper and tabletop features can shift in that arm's wrist image because the camera moved. An object remaining centered in a moving wrist image alone does not prove it is grasped. Compare the object with stationary scene references in the fixed front view and another usable view, accounting for any motion of that view's arm as well. Choose the current view that actually exposes the contact region; do not assume either wrist always supplies a side view.

For multiple pixels, collect ALL coordinates first and call to_world_many once, then inspect or print the returned Spots. For example: pixels=[(u,v) for v in rows for u in cols]; points=robot.to_world_many('head', pixels). Do not scan a grid using repeated to_world calls or one to_world_many call per row: each call refreshes and repeats depth registration. One batch shares one captured view and its camera pose; it does not guarantee hardware synchronization of RGB, depth and feedback. Obtain a new batch after moving the arm or paper.

Use to_world's measured-depth route first. If it returns xyz=None, obtain a new view, use an explicitly known horizontal plane with z, or triangulate the same visible point with pair=(cam2,xy2). Never assume missing depth means the point lies on the table. Check Spot.warning and mm_per_px: transparency, reflections, occlusion and mixed depth at boundaries can make a point unreliable. A single surface point does not establish the object's full size or hidden shape.

Missing or stale depth is discarded per camera. RGB and other cameras can remain available; a depth-based to_world query then returns xyz=None with a warning naming the unavailable stream. Do not repeatedly retry the same missing stream or invent a plane height; use another calibrated camera or report that the measurement is unavailable.

Cross-check world points by projecting them with to_pixel and marking them in look. In the full K, fx and fy can differ and the principal point can be off-centre. The robot's own pixels come from projecting approximate right-arm link capsules plus measured depth, including left-arm capsules when its base transform is available; the model is coarser than the real surfaces, so do not grasp from hidden pixels in occluded areas.

After moving the arm or an object, inspect a fresh picture and locate the relevant points again. Old coordinates are not evidence that an object stayed put, and there is no automatic object tracking. The conversation keeps the starting pictures and the most recent ones; older pictures are replaced by a note, so use look to see the current state.

Use head and right_wrist for geometry when calibrated. The left wrist also supports geometry when the left arm is connected and its base transform, hand-eye and RGB intrinsics are loaded; otherwise it provides images only. Depth samples are projected into RGB using camera metadata. Gaps and foreground boundaries can produce missing or unreliable points.
