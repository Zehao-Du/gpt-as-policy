# 前相机到左臂基座标定：双相机共视标定板

主程序：[`scripts/shared_board.py`](../scripts/shared_board.py)。复用已经完成的[左腕手眼标定](README_left_hand_eye.md)，让前相机和左腕相机同时观察同一块桌面棋盘格，结合左臂关节反馈，计算前相机与左臂基座之间的外参。

**板放在桌上或固定支架上，不与左臂末端固连。** 每次拍摄时板和左臂均须停稳，前相机及左腕相机安装关系在全部采集中保持不变。程序只读 ROS 图像和左臂 CAN，不使能、不运动机械臂，不控制夹爪，不调用模型。

本页替代之前“板固定在左臂末端”的主操作流程。旧 [`eye_to_hand.py`](../scripts/eye_to_hand.py) 保留用于该另一种布置，但旧采样不能用于新脚本，新脚本会拒绝旧格式。

## 1. 输入和输出

使用现有实物板，参数与 [`README_hand_eye.md`](README_hand_eye.md) 一致：

| 项目 | 内容 |
| --- | --- |
| 标定板 | 普通棋盘格，12×9 方格、11×8 内角点，每格 15 mm，图案 180×135 mm |
| 规格文件 | `/home/agilex/users/zehao/tools/aloha/data_collect/hand_eye_calibration/board_spec.json` |
| 左腕手眼结果 | `hybrid_rollout/aloha/calibration/left_wrist/left_wrist_candidate.json` |
| 前相机 | `/camera_f/color/image_raw` 和 `/camera_f/color/camera_info` |
| 左腕相机 | `/camera_l/color/image_raw` 和 `/camera_l/color/camera_info` |
| 左臂反馈 | 默认 `can2` |

`--board` 默认使用仓库的同规格 `scripts/board_spec.json`；`--hand-eye` 默认使用上表中的左腕结果。两者均按脚本位置解析，不受当前目录影响。下文仍从项目根目录运行，确保 Python 模块及输出相对路径一致。

输出：

```text
T_left_base_camera：前相机 RGB optical → 左臂 base_link
T_camera_left_base：左臂 base_link → 前相机 RGB optical
```

所有变换的平移单位为米。相机采用 OpenCV optical 坐标：X 右、Y 下、Z 前。无需深度图；每台相机使用自己的 RGB CameraInfo 和畸变参数做 PnP。

## 2. 环境、相机和 CAN

```bash
source /opt/ros/humble/setup.bash
conda activate aloha
cd /home/agilex/users/zehao/GPT-as-Policy
python -m hybrid_rollout.aloha.scripts.shared_board --help
```

保持已有前相机和左腕相机运行。未启动时：

```bash
/home/agilex/users/zehao/tools/aloha/data_collect/start_cameras.sh
```

确认 `can2` 实际连接左臂，且没有其他 SDK/策略/ROS 机械臂控制程序争用该接口。`ip -details link show can2` 应显示接口包含 `UP`、`bitrate 1000000`。如果尚未启动，且已确认接线：

```bash
sudo ip link set dev can2 up type can bitrate 1000000
```

采集脚本不会自动配置 CAN。现场使用允许的手动或示教方式调整左臂；每次停稳后再采样。

另开有图形桌面的终端看图，使用系统 Python 避免 Conda base 的 Python 3.12 与 ROS Humble Python 3.10 扩展冲突：

```bash
source /opt/ros/humble/setup.bash
/usr/bin/python3 /opt/ros/humble/lib/rqt_image_view/rqt_image_view
```

分别选择前相机和左腕话题，确保两者都能完整看到板的**同一面**。可以开两个窗口。该实时画面只用于布置，采样确认须检查下一节保存的两张冻结预览。

## 3. 采集拟合组

把棋盘格贴平固定到桌面或支架，让两台相机都能清晰识别。无需知道板在桌上的精确位置。不要手持晃动着采样。

```bash
python -m hybrid_rollout.aloha.scripts.shared_board collect \
  --board /home/agilex/users/zehao/tools/aloha/data_collect/hand_eye_calibration/board_spec.json \
  --hand-eye hybrid_rollout/aloha/calibration/left_wrist/left_wrist_candidate.json \
  --output hybrid_rollout/aloha/calibration/left_front/shared_fit.json
```

每个观测按以下步骤采集：

1. 左臂和板停稳后，在采集终端按 Enter。
2. 程序读取两路 RGB/CameraInfo 和左臂关节反馈，检测板并保存预览。优先打开终端打印的 **`shared_fit_001_review.png`**：它把两路板区域裁剪放大、并排显示，去掉密集角点连线，把三个大标签移到板外，用细引线指向对应角点。
3. 图中 `O` 为黄色、`+X` 为青色、`+Y` 为粉色，检查是否对应板上**同一个物理原点和方向**。每次只保存这一张 1800×800 的双视角对照图，左右各 900×800。图案虽然相同，两台相机的观察角度不同，角点检测顺序可能相反；不要仅比较屏幕上下左右。
4. 若一致，在采集终端输入 `y` 接受。若左腕角点顺序与前相机正好相反，输入 `r`，程序反转左腕角点序、更新放大对照图，再要求输入 `y` 确认；此时重新打开更新后的图片，避免查看器显示旧缓存。其他输入均跳过该样本。
5. 接受后立即写入 JSON。返回主提示后可调整左臂姿态，或移动并重新固定桌上的板，再采下一组；输入 `q` 结束。

`O` 在另一角、或者 `+X/+Y` 不对应时，不能仅因两张图都识别到 88 个角点就接受。`r` 只修正普通矩形棋盘格完整角点序的 180° 反转；不是任意错点或遮挡的修复。必要时给板外边缘做可见标记帮助辨认物理方向，不要遮住内角点。ChArUco 板用 ID 定义坐标，不需要这一步手动反序；本次直接复用普通棋盘格即可。

建议拟合组 12～20 个有效观测，程序最低需要 6 个。覆盖不同左臂姿态、板位置、距离和倾角，不能只重复同一姿态。板可在观测之间移动，每次拍摄时必须静止。前相机不能移动，左腕相机相对法兰不能松动。

默认检查：RGB 接收时间在 0.5 秒内；两路图像及 CAN 时间戳的最大差不超过 0.15 秒；间隔 0.3 秒的两次关节反馈更新且任一关节变化不超过 0.003 rad；光学 frame ID 一致；左腕 frame ID 与手眼结果相同；SDK/本地正解一致；两路板 PnP 重投影误差各不超过 1.5 px。程序不做硬件同步，仍需人工确保静止。严格时间差可通过 `--max-skew-s` 设置，但不要用放宽阈值掩盖时间源错误。

可用参数：`--can-interface`、`--front-image-topic`、`--front-info-topic`、`--wrist-image-topic`、`--wrist-info-topic`。不要把右腕话题传给左腕参数。

每个样本将三份输入变换、合成变换、关节角、两路内参/时间戳、PnP 残差和原点确认状态保存到 JSON，图片只保存 `*_review.png`，路径记录在 `review_preview`。输入 `r` 时更新同一张对照图。裁剪放大只改善查看，不能恢复原图中不存在的细节；原图中板太小或失焦时仍需调整实际视角。数据集内嵌所用手眼矩阵、来源路径和 SHA-256。拟合与验证必须使用同一份手眼结果。已有 JSON 不覆盖，重新采集请换输出文件名。

程序运行期间修改代码不会更新已经启动的采集进程。若还在旧的原点确认提示，先输入 `n` 跳过，在下一次 `Enter=capture, q=finish` 提示输入 `q` 退出，再重跑命令；若已保存数据，使用新的输出文件名。

## 4. 可选：独立验证组

已有拟合组时可以直接跳到第 5 节求外参，不需要再采验证组。若希望检查独立样本，结束拟合组后保持前相机、左腕安装关系和手眼结果不变，改变桌面板的位置/倾角，并选择不同左臂姿态，重新采集至少 6 个、推荐 8～12 个观测。与手眼标定不同，这里不要求两组板固定在各自单一位置：只要每次拍摄时板静止，两组内都可逐次换板位置。

```bash
python -m hybrid_rollout.aloha.scripts.shared_board collect \
  --board /home/agilex/users/zehao/tools/aloha/data_collect/hand_eye_calibration/board_spec.json \
  --hand-eye hybrid_rollout/aloha/calibration/left_wrist/left_wrist_candidate.json \
  --output hybrid_rollout/aloha/calibration/left_front/shared_holdout.json
```

每次仍需确认对照图中两个视角的物理原点和轴一致。不要复制拟合组或从同一 JSON 切分验证组；求解拒绝重复观测。

## 5. 直接求外参

仅使用已采集的拟合组：

```bash
python -m hybrid_rollout.aloha.scripts.shared_board solve \
  --fit hybrid_rollout/aloha/calibration/left_front/shared_fit.json \
  --output hybrid_rollout/aloha/calibration/left_front/left_front_candidate.json
```

这条命令不需要 ROS、CAN 或相机在线，也不需要退出正在运行的采集程序；但应先确认本次样本已输入 `y` 并保存。结果标记为 `candidate_fit_only`，`independent_validation=false`、`validation_passed=null`，保留拟合残差但不以残差阈值阻止输出，退出码为 0。原点对应确认仍是保证坐标合成正确的采样步骤，不属于独立验证。

可选：若已采集独立验证组，在上面命令中增加 `--holdout hybrid_rollout/aloha/calibration/left_front/shared_holdout.json`，并使用新的输出文件名。

使用 `T_A_B` 表示 B → A，每个观测的计算为：

```text
G = T_left_base_link6             # 左臂反馈正解
X = T_link6_left_wrist            # 已有左腕手眼 T_flange_wrist
W = T_left_wrist_board            # 左腕检测板
F = T_front_board                 # 前相机检测同一块板

T_left_base_front = G @ X @ W @ inv(F)
```

程序不重新求解手眼。对拟合组的平移取均值、旋转取 SO(3) 均值，得到固定的前相机到左基座外参。若提供验证组，拟合组和验证组均与这个**拟合组均值**比较，验证组不重新求均值。

只有提供 `--holdout` 时才执行独立验证并据此返回状态。默认阈值为每个样本平移残差 ≤10 mm、旋转残差 ≤2°，可通过 `--max-translation-m`、`--max-rotation-deg` 指定任务要求。只用拟合组时，阈值只用于记录 `fit_within_thresholds`。

- 仅拟合：`candidate_fit_only`，退出码 0，不声称独立验证通过。
- 独立验证通过：`candidate_holdout_passed`，退出码 0。
- 超限：仍保存诊断，`candidate_validation_failed`，退出码 2。
- 非法数据、混用旧数据/手眼结果、未确认原点、重复观测：报错。

输出包含双向外参、逐样本残差、两组最大/RMS 平移及最大旋转残差，以及完整手眼来源。当前左腕候选的手眼验证最大残差约 17.3 mm、4.06°，会原样记录并在采集启动时打印。新的验证只检查这条组合链的一致性，不会修正或消除旧手眼误差；不要只为得到“通过”而放宽阈值。应检查大残差样本、角点原点、板平整度和安装状态，并用独立物理点验证实际精度。

## 6. 可选：导出左右基座变换

若已有右臂到前相机的标定，确认使用同一台、相同 RGB optical 坐标系且未移动的前相机，可组合出 `left_base_pose`：

```bash
python -m hybrid_rollout.aloha.scripts.shared_board solve \
  --fit hybrid_rollout/aloha/calibration/left_front/shared_fit.json \
  --right-extrinsics hybrid_rollout/aloha/aloha_piperx/agx_arm_urdf/piper_x/urdf/base_extrinsics.json \
  --shared-camera-frame-id camera_f_color_optical_frame \
  --output hybrid_rollout/aloha/calibration/left_front/dual_base_candidate.json
```

将 frame ID 换成采集结果中前相机实际值，并人工核对旧右臂文件的前相机序列号。旧文件没有光学 frame ID，显式参数是使用者对共同相机的声明，不能自动验证物理身份。

```text
T_right_base_left_base = T_right_base_front @ inv(T_left_base_front)
```

仅拟合或独立验证通过时，`dual_arm.left_base_pose` 给出 `[x,y,z,roll,pitch,yaw]`，单位米和度，旋转为 SciPy 外在 xyz 约定，并标记是否做过独立验证。显式提供验证组且验证失败时不输出该字段。组合精度同时受旧右臂外参和左腕手眼精度影响。

求解脚本不会修改运行配置。目前项目的 `config/default.json` 已通过 `backends.sdk.left_front_extrinsics_path` 指向本次 `left_front_candidate.json`。运行 `--arms both` 时会自动合成 `left_base_pose`，并加载结果中嵌入的左腕手眼以启用左腕空间计算；两臂状态与相机点统一到右基座。显式 `left_base_pose` 可覆盖自动合成值。命令和链路见 [双臂控制说明](README_dual_control.md)。坐标标定不增加碰撞规划能力。

## 7. 离线测试

```bash
python -m unittest hybrid_rollout.aloha.tests.test_shared_board \
  hybrid_rollout.aloha.tests.test_hand_eye \
  hybrid_rollout.aloha.tests.test_eye_to_hand -v
```

覆盖已知变换恢复、板逐次移动、有噪声数据、验证组整体偏差、左右坐标组合、原点反序、两路时间戳检查、手眼/旧数据混用拒绝，以及不调用运动接口的采集流程。未连接真实硬件。
