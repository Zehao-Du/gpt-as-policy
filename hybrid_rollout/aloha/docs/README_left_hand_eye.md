# 左腕相机手眼标定（复用 hand_eye.py）

使用与[右腕标定](README_hand_eye.md)相同的 [`scripts/hand_eye.py`](../scripts/hand_eye.py)，通过 `--arm left` 选择左臂。采集只读取左臂 CAN 与左腕相机，不使能、不移动机械臂，不调用 GPT。

本次是**相机固定在左腕，标定板固定在桌上**：左腕相机随左臂运动，板不与左臂末端固连。完成后可继续做[前相机与左臂基座标定](README_left_front_calibration.md)：新脚本复用手眼结果，让前相机和左腕共视桌面板，重新采集双相机数据。不能直接复用本次只有左腕图像的采样文件。

## 1. 准备

复用现有普通棋盘格：12×9 方格、11×8 内角点、每格 15 mm、图案 180×135 mm，无需重新打印。使用原右腕文档中的规格文件：

```text
/home/agilex/users/zehao/tools/aloha/data_collect/hand_eye_calibration/board_spec.json
```

仓库副本是 [`scripts/board_spec.json`](../scripts/board_spec.json)。尺量确认实物每格 15 mm，板贴平固定于桌面，避免反光。两组采样必须使用同一块板及相同规格。普通棋盘格角点可能出现对称方向翻转，避免板在画面中倒转，检查保存的角点图。

确认左腕相机固定牢靠，采集与验证之间不能改变相机相对左臂法兰的安装位置。左臂默认 CAN 为 `can2`，请核对实际接线；本程序不自动配置 CAN。停止争用该 CAN 的其他 SDK/策略/ROS 控制进程，使用现场允许的示教或手动方式调整左臂。右臂不参与本次采样。

在仓库根目录准备环境：

```bash
source /opt/ros/humble/setup.bash
conda activate aloha
cd /home/agilex/users/zehao/GPT-as-Policy
```

仅当相机未运行时启动：

```bash
/home/agilex/users/zehao/tools/aloha/data_collect/start_cameras.sh
```

另开有图形桌面的终端，使用系统 Python 3.10 查看左腕画面：

```bash
source /opt/ros/humble/setup.bash
/usr/bin/python3 /opt/ros/humble/lib/rqt_image_view/rqt_image_view
```

本机 Conda base 是 Python 3.12，ROS Humble 的 `rclpy` 扩展为 Python 3.10 编译。直接 `ros2 run` 可能通过 `env python3` 选中 base，报 `_rclpy_pybind11` / `cpython-312` 缺失；一次 `conda deactivate` 不一定退出 base，`source` ROS 也不会切换解释器。显式指定 `/usr/bin/python3` 可避免这个启动错误。采集程序继续在 `aloha` 环境中运行。

选择 `/camera_l/color/image_raw`。采集程序同时订阅 `/camera_l/color/camera_info`，从实时 CameraInfo 读取内参和畸变；不需要深度数据。

## 2. 拟合组：板固定在桌上，移动左臂

在 aloha 环境执行：

```bash
python -m hybrid_rollout.aloha.scripts.hand_eye collect \
  --arm left \
  --board /home/agilex/users/zehao/tools/aloha/data_collect/hand_eye_calibration/board_spec.json \
  --output hybrid_rollout/aloha/calibration/left_wrist/fit.json
```

`--arm left` 自动选择 `can2`、`/camera_l/color/image_raw` 和 `/camera_l/color/camera_info`；若实际接口不同，显式加 `--can-interface 实际接口`。两个相机话题也可用 `--image-topic`、`--info-topic` 覆盖，但必须为左腕同一 RGB optical frame。

手动改变左臂位置和姿态，保持棋盘格在画面中清晰完整；每次停稳后按 Enter，输入 `q` 结束。建议至少 12～20 个有效姿态，改变距离、俯仰、旋转方向，不要只平移或只绕单轴旋转。每组程序最低接收 6 个样本供求解，数量达到下限不代表姿态激励充分。

程序检查图像新鲜度、图像/CAN 时间差（≤0.15 秒）、SDK 与本地正解一致性、角点检测和重投影误差（≤1.5 px），并拒绝与前一姿态过近的样本（平移小于 2 cm 且转动小于 8°）。默认停稳检查比较间隔 0.3 秒的两次新关节反馈，任一关节变化不能超过 0.003 rad；仍需人工确保图像曝光时机械臂静止。时间戳检查失败时先检查两端时间源。

每次成功采样保存 JSON 和 `fit_001.jpg` 等角点预览。`T_base_link6` 此时是**左臂基座到左臂法兰位姿**，`kind` 为 `aloha_left_hand_eye_samples_v1`，并显式记录 `arm=left`。已有文件不会覆盖，重新采样请更换文件名。

## 3. 验证组：移动桌上标定板，再固定

结束拟合组采样后，将板移动到桌面另一处并重新固定；保持左腕相机安装不变。建议板位置变化超过 5 cm 或方向变化超过 10°，程序会检查两组估计的板位姿确实改变。组内采集期间板保持静止。

```bash
python -m hybrid_rollout.aloha.scripts.hand_eye collect \
  --arm left \
  --board /home/agilex/users/zehao/tools/aloha/data_collect/hand_eye_calibration/board_spec.json \
  --output hybrid_rollout/aloha/calibration/left_wrist/holdout.json
```

采集至少 6 个、推荐 8～12 个不同姿态。不要把板移动前后的样本混在一个 JSON 内，不要改板规格。验证比较的是每组内部推算出的板位姿是否一致；两组板的绝对位置本来就不同。

## 4. 求解

```bash
python -m hybrid_rollout.aloha.scripts.hand_eye solve \
  --arm left \
  --fit hybrid_rollout/aloha/calibration/left_wrist/fit.json \
  --holdout hybrid_rollout/aloha/calibration/left_wrist/holdout.json \
  --output hybrid_rollout/aloha/calibration/left_wrist/left_wrist_candidate.json
```

求解仅使用拟合组，验证组检查已求外参的一致性。求解输出包括：

| 字段 | 含义 |
| --- | --- |
| `arm` | `left`，避免与右腕结果混淆 |
| `T_flange_wrist` | 左腕 RGB optical → 左臂 link6 |
| `T_wrist_flange` | 左臂 link6 → 左腕 RGB optical |
| `T_base_board_fit` / `T_base_board_holdout` | 两组板在左臂基座中的估计位姿 |
| `fit_errors` / `holdout_errors` | 逐样本的板位姿平移、旋转残差 |
| `holdout_max_translation_m` / `holdout_max_rotation_deg` | 验证组最大残差 |

矩阵含义为：

```text
p_left_link6 = T_flange_wrist @ p_left_camera
T_left_base_left_camera(q) = T_left_base_link6(q) @ T_flange_wrist
```

这些都是三维齐次变换，平移单位米，RGB optical 坐标轴为 X 右、Y 下、Z 前。保留的旧 `frame_convention` 字段用于兼容旧格式，描述相机到基座的一般约定；`T_flange_wrist` 的直接作用方向以新字段 `transform_convention` 为准。

**当前求解器保存的是候选结果，没有自动残差通过阈值。** `candidate_independent_board_reposition_checked` 仅表示完成了移动板验证流程；应检查所有残差、角点顺序和姿态覆盖，再用独立物理参考检查实际偏差。残差小不证明真实指尖定位精度。

结果不会自动写入运行配置。当前 Agentic 的 `vision.py` 尚未加载左腕外参；完成此标定后，还需单独接入左腕标定与 CameraInfo 才能启用左腕 `to_world()`。也不要将左腕结果填到现有右腕专用的 `wrist_extrinsics_path`，程序会拒绝该侧别错误。

## 5. 离线测试

```bash
python -m unittest hybrid_rollout.aloha.tests.test_hand_eye \
  hybrid_rollout.aloha.tests.test_eye_to_hand -v
```

覆盖左右腕已知外参恢复、左右样本混用拒绝、CAN/相机路由、只读采样，以及前相机标定的回归检查。不连接设备，不请求模型。
