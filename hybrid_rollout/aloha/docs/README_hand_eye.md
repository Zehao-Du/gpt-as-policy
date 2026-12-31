# ALOHA 左右腕相机手眼标定

运行程序：[`hand_eye.py`](../scripts/hand_eye.py)。同一程序支持左右腕：`collect --arm left` 选择左臂，省略 `--arm` 保持原来的右臂默认。左腕完整操作命令见 [`README_left_hand_eye.md`](README_left_hand_eye.md)，下文保留右腕历史记录和操作流程。

输出 `T_flange_wrist` 将所选腕部 RGB 光学坐标**转换到同侧 `link6` 法兰坐标**：`p_link6 = T_flange_wrist @ p_color_optical`，并输出反向矩阵 `T_wrist_flange`。采样只连接所选机械臂 CAN **读取**关节反馈，并订阅同侧腕部 RGB 与 `CameraInfo`；程序不会使能、移动机械臂或调用 GPT。

| collect 参数 | 默认 CAN | 默认 RGB | 默认 CameraInfo |
| --- | --- | --- | --- |
| `--arm right`（默认） | `can1` | `/camera_r/color/image_raw` | `/camera_r/color/camera_info` |
| `--arm left` | `can2` | `/camera_l/color/image_raw` | `/camera_l/color/camera_info` |

CAN 与相机话题均可显式覆盖。新数据和结果会标记 `arm`，求解拒绝左右样本混用，旧的右臂采样文件仍兼容。`solve --arm left` 可显式校验侧别，也可省略让程序根据数据推断。采集默认增加 0.3 秒的关节静止检查。

标定板在一组采样期间必须固定在桌上，右腕相机随右臂改变观察姿态。程序用棋盘格或 ChArUco 角点求 `T_color_optical_board`，用 Piper-X URDF 正解求 `T_base_link6`，再求手眼变换。求解后，将板子移到**另一个位置**重新采集独立验证数据。此步骤不会标定前相机，也不会验证手指碰撞网格或深度测距误差。

## 准备

采集需要右腕相机话题和 `can1` 上的右臂反馈。不要同时运行 `run.py` 或另一个占用右臂 CAN 的 SDK 程序。

现有 `board.jpeg` 是**普通棋盘格**：12 × 9 个方格，11 × 8 个内角点。已按每格 **15 mm** 保存 [`board_spec.json`](../scripts/board_spec.json)，图案尺寸为 **180 × 135 mm**。本次的板规格、板照片、两组采样 JSON、角点图片和候选外参已复制到 `/home/agilex/users/zehao/tools/aloha/data_collect/hand_eye_calibration/`；下面的命令直接使用该长期目录。原始 `/tmp/aloha-hand-eye/` 仍是临时副本。

不需要重新打印已有的棋盘格。照片无法证明实物尺寸；若尺量结果不是每格 15 mm，先修改 `board_spec.json` 中的 `square_m`。把板贴平、固定，避免反光和遮挡。两组采样必须使用同一份规格文件，不要在采样中途更换板。

确认 `/camera_r/color/image_raw` 与 `/camera_r/color/camera_info` 对应同一台相机、同一分辨率；程序会检查图像和内参的尺寸及 frame ID。相机内参取自实时 `CameraInfo`，不从伪彩深度图估计。

## 第一组：三个终端同时使用

**终端 1：启动相机。**脚本会在 `aloha_camera` tmux 会话中启动三台相机；若该会话已在运行，无需重复启动。

```bash
/home/agilex/users/zehao/tools/aloha/data_collect/start_cameras.sh
```

**终端 2：查看右腕画面。**在有图形桌面的终端使用系统 Python 3.10 启动：

```bash
source /opt/ros/humble/setup.bash
/usr/bin/python3 /opt/ros/humble/lib/rqt_image_view/rqt_image_view
```

`rqt_image_view` 的启动脚本使用 `#!/usr/bin/env python3`，直接用 `ros2 run` 时可能选中 Conda base 的 Python 3.12，而本机 ROS Humble 的 `rclpy` 扩展为 Python 3.10 编译，从而出现 `No module named 'rclpy._rclpy_pybind11'` / `cpython-312` 缺失错误。仅 `source` ROS 不会切换解释器，单次 `conda deactivate` 也可能只是退回 base。上面的显式系统解释器命令避免依赖 PATH；标定采集仍在 `aloha` 环境中运行。

在窗口顶部的话题下拉框选择 `/camera_r/color/image_raw`。这是采样程序读取的同一路 RGB 画面；看图程序只订阅 ROS 话题，不额外打开相机设备。

**终端 3：采集第一组数据。**先加载 ROS 2、进入 `aloha` 环境并切到仓库根目录；若当前终端已完成这些准备，可直接运行最后一条命令。

```bash
source /opt/ros/humble/setup.bash
conda activate aloha
cd /home/agilex/users/zehao/GPT-as-Policy
python -m hybrid_rollout.aloha.scripts.hand_eye collect \
  --board /home/agilex/users/zehao/tools/aloha/data_collect/hand_eye_calibration/board_spec.json \
  --output /home/agilex/users/zehao/tools/aloha/data_collect/hand_eye_calibration/fit_new.json
```

本次已采集并归档 `fit.json`，上述 `fit_new.json` 只用于以后重新采样；程序不会覆盖已存在的数据。用现场允许的示教或手动方式改变右臂姿态。**在终端 2 确认板仍可见，每次停稳后到终端 3 按 Enter**；输入 `q` 结束。建议采集至少 12 个有效姿态，改变位置、距离、俯仰和旋转，不要只平移。程序拒绝过期图像、图像与关节时间差大于 0.15 秒、可见角点少于 8 个、重投影 RMS 大于 1.5 px、与上一姿态过于接近的样本。每个接受的样本会写入 JSON，并保存一张带检测角点的 JPEG，供人工检查。中途退出时，已接受的数据仍保留；如要重采，请使用新的输出文件名。

图像与关节反馈的时间戳必须使用同一时钟源；如果每次都因时间戳差异被拒绝，先核对 ROS 时间与 SDK CAN 时间，不要直接放宽阈值。采集时右臂应保持静止，因为图像和 CAN 反馈并非硬件同步触发。

如果启动采样时报“已收到关节反馈，但 15 秒内未收到完整固件信息响应”，说明 CAN 接口已经收到关节报文，问题发生在 SDK 的固件信息查询。`prepare_can.sh` 只负责设置接口与 1 Mbps 波特率。本机右臂实测会对一次 `4AF` 查询交错返回两份固件回复，原 SDK 会把两份错误拼接，从而把 `r_X_Pipe` 当成版本。采样程序现会独立重新查询、拆分镜像回复；收到 18～22 帧时允许最多四帧镜像回复缺失，但必须能核对硬件标识、机型及唯一的固件版本。若两个控制器的版本冲突，或关键字段两份都缺失，仍会报错。本机只读验证得到 `S-V1.9-1`；另一次完整 SDK 启动中实测有三帧镜像缺失。若仍失败，可在另一个终端运行 `timeout 20 candump can1,4AF:7FF`，同时重新启动采样，观察 `4AF` 帧；这条命令只监听，不发送 CAN 指令。不要用猜测的固件版本绕过检查。

## 第二组：移动标定板，采集独立验证数据

结束第一组后，将**同一块板**移动到桌上另一处并重新固定。第二组的 `--board` 仍指向同一个 `board_spec.json`：它只定义棋盘格为 12 × 9、每格 15 mm，**不记录板在桌上的位置**。移动后应改变的是输出数据文件，使用 `holdout.json`，不要修改方格尺寸或复用 `fit.json`。程序要求两组求出的板位姿至少相差 5 cm 或 10°，否则拒绝把第二组称为移动板验证。第二组内部板仍须保持不动，采集至少 6 个有效姿态，最好 8～12 个，且仍要有不同旋转。

保留终端 1 的相机和终端 2 的看图窗口，在终端 3 运行：

```bash
python -m hybrid_rollout.aloha.scripts.hand_eye collect \
  --board /home/agilex/users/zehao/tools/aloha/data_collect/hand_eye_calibration/board_spec.json \
  --output /home/agilex/users/zehao/tools/aloha/data_collect/hand_eye_calibration/holdout_new.json
```

本次已归档 `holdout.json`，上述 `holdout_new.json` 只用于以后重新采样。不能把板移动前后的样本混在同一个 `fit.json` 中。板移动后，其 `T_base_board` 本来就会变化；验证比较的是**第二组各姿态推得的板位姿是否一致**，不是比较两组的绝对板位姿。

## 求解与检查

```bash
python -m hybrid_rollout.aloha.scripts.hand_eye solve \
  --fit /home/agilex/users/zehao/tools/aloha/data_collect/hand_eye_calibration/fit_new.json \
  --holdout /home/agilex/users/zehao/tools/aloha/data_collect/hand_eye_calibration/holdout_new.json \
  --output /home/agilex/users/zehao/tools/aloha/data_collect/hand_eye_calibration/right_wrist_candidate_new.json
```

本次已归档 `right_wrist_candidate.json`，上述 `_new.json` 文件名用于以后重新求解，避免覆盖。结果包含 `T_flange_wrist`、两组每个样本的平移与旋转残差、独立验证组的最大平移误差。候选文件中的 `source_fit` 和 `source_holdout` 是求解时的原始 `/tmp` 路径；对应数据的长期副本是此目录的 `fit.json` 和 `holdout.json`。输出默认不会改写当前 [`base_extrinsics.json`](../aloha_piperx/agx_arm_urdf/piper_x/urdf/base_extrinsics.json)，因此不会悄悄影响运行中的桌面间隙估计。

先检查保存的角点图片、各姿态覆盖范围及 `fit_errors`／`holdout_errors`。验证组的残差小，只说明同一块板在不同姿态下的**内部一致性**；并不单独证明相机到真实指尖或桌面的绝对精度。当前程序可从配置选择新右腕外参，无需改写旧 JSON。现场粗量底座底面到桌面的高度差为 2.5～3 cm，单姿态新右腕估计约为 -2.6 cm；仍需在不同姿态下复核，并独立检查指尖模型。前相机外参仍是单独的候选值。

## 新旧右腕外参对比

ALOHA [`config/default.json`](../config/default.json) 的 `wrist_extrinsics_path` 指向归档的 `right_wrist_candidate.json`，`clearance_source` 默认为 `new`。正常运行使用新右腕外参拟合桌面；两路结果都可用且差异不超过 3.5 cm 时，候选指尖间隙使用右腕桌面高度；右腕桌面不可用时回退前相机。旧值可在运行时用 `--clearance-source legacy` 恢复。只读比较命令如下：

```bash
python /home/agilex/users/zehao/GPT-as-Policy/hybrid_rollout/aloha/run.py \
  --compare-extrinsics --no-execute
```

这个模式读取同一时刻的前相机与右腕原始深度、右臂关节反馈，分别用旧／新右腕外参拟合桌面，输出 10 帧的桌面高度及相对前相机的差值，然后退出。**不会调用 GPT，不会使能或移动机械臂**；仍需相机话题和右臂 CAN 反馈。若要比较不同位置，先用现场允许的方式将右臂移到另一个静止姿态，再重新运行此命令。前相机本身的外参尚未独立验证，所以“更接近前相机”只是相互一致性指标，不是绝对真值。

新右腕外参与候选指尖间隙会随 `depth_clearance_estimate` 输入 GPT；桌面来源在 `table_height_source` 中标明。前相机外参未改，至少 2.5 cm 的不确定度下限仍保留。两相机桌面高度差超过 3.5 cm 时结果标记为不一致，不输出可用的候选间隙。这个数值只作观测与辅助推理，不会自动触发机械臂动作。

可用以下命令运行不连接硬件的几何测试：

```bash
/home/agilex/miniforge3/envs/aloha/bin/python -m unittest hybrid_rollout.aloha.tests.test_hand_eye
```
