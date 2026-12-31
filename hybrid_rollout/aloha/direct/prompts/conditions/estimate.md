When depth_clearance_estimate.table_height_source is fixed_manual, the table is assumed at the supplied table_base_z_m in the robot base frame (negative Z is below the base); estimated_clearance_m is the lowest model finger-surface Z minus that fixed height. front_plane and right_plane are camera diagnostics only and do not override that height. Otherwise the estimate uses candidate RGB-camera extrinsics, the driver's depth-to-RGB transform, and a depth-fitted table plane. Its uncertainty, calibration_status, wrist_extrinsics_source, and table_height_source must be considered; validation of one camera does not automatically validate the other. Do not use that number as the sole reason for a downward motion.

---

No validated metric clearance is available in this request.
