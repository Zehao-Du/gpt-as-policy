# 双臂控制与统一坐标系

在仓库根目录 `/home/agilex/users/zehao/GPT-as-Policy`、加载 ROS 2 的 `aloha` 环境中运行。右臂为 `can1`，左臂为 `can2`，两路 CAN 和相机需已启动。

```bash
# 读取两臂反馈、检查模型和相机输入；不调用 Codex、不使能机械臂
python -m hybrid_rollout.aloha.run --policy agentic --arms both --check-inputs

# 可选：读相机几何、预览两臂保持当前位置；不调用 Codex、不下发动作
python -m hybrid_rollout.aloha.run --policy agentic --arms both --no-execute \
  --script hybrid_rollout/aloha/scripts/inspect_dual.py

# 让 Codex 观察场景和预览动作
python -m hybrid_rollout.aloha.run --policy agentic --arms both --no-execute

# 允许 Codex 控制双臂
python -m hybrid_rollout.aloha.run --policy agentic --arms both --execute
```

`--arms both` 对 Agentic 和 Direct 均生效。默认仍连接右臂；双臂运行必须显式给出 `--execute` 才会使能和下发动作。选择具体任务可加 `--task-type TASK`；自定义任务目标可用 `--prompt "任务目标"`。

启动读取到 CAN 反馈后，程序立即检查所连接两臂各六个关节是否位于 SDK 配置范围内。任一关节起始超限就直接报错退出，不进入模型决策，也不使能或下发运动；预览和 `--check-inputs` 同样检查。错误使用物理编号 J1～J6，同时显示旧字段名，例如 `left J4 (left_joint_3)`，并列出实测值、上下限和超出量。检查沿用 SDK 实际范围，不自动裁剪或放宽。`home` 的目标是会话起始姿态，不能用来恢复已经超限的起始状态。

## 坐标链路

`T_A_B` 将 B 系坐标转换到 A 系。运行时以右臂 `base_link` 为 world：

```text
T_right_base_left_base = T_right_base_front @ inv(T_left_base_front)

右臂反馈：q_right → FK → 右基座中的 TCP
左臂反馈：q_left  → FK → 左基座中的 TCP → T_right_base_left_base → world

前相机点：RGB 像素 + 对齐后的深度 → 前相机 optical → T_right_base_front → world
左腕相机：T_world_left_wrist = T_right_base_left_base @ FK_left(q) @ T_link6_left_wrist
右腕相机：T_world_right_wrist = FK_right(q) @ T_link6_right_wrist

左臂目标：world TCP 位姿 → inv(T_right_base_left_base) → 左基座 → 减去 TCP 偏移 → IK
执行下发：左 7 维 + 右 7 维 → 配对轨迹与速度检查 → 对应 CAN
```

平移单位米；标定矩阵采用 OpenCV optical（X 右、Y 下、Z 前）。HexaShell 在相机适配时转换其内部相机约定，不需要用户翻图或手动交换轴。

Agentic 中，`robot.state()` 的两臂位姿、`robot.to_world()` 的测量点和 `robot.goto()` 的目标都在 world 中。例如在图上选定物体像素后：

```python
spot = robot.to_world("head", (u, v))
print(spot)  # 检查深度是否有效、warning 和 xyz
if spot.xyz is not None:
    x, y, z = spot.xyz
    print(robot.goto("left", xyz=(x, y, z + 0.05), dry_run=True))
```

上例只做预览；目标还需满足左臂可达性和单步位移限制。`by=(dx,dy,dz)` 也是 world 方向。双臂模式支持 `goto("left", ...)`、`goto("right", ...)`、`gripper`、`home` 和 `both`。Direct 的绝对 EEF 模式同样使用合成后的基座变换，但 Direct 的 EEF 控制点仍是法兰，Agentic 的控制点是模型 TCP。

测量多个角点或扫描像素网格时，使用 `spots = robot.to_world_many("head", [(u1,v1), (u2,v2), ...])`，将全部点放在同一次调用中；也支持已标定的左、右腕相机。结果按输入顺序排列，每项都是 `Spot`。一次批量查询共用一次观测、深度配准和机械臂反馈，避免逐点重复计算；每次新调用仍会刷新。可选 `z=已知world高度` 适用于整批点，最多 4096 点。使用与限制见 [同一帧批量测点](../README.md#同一帧批量测点)。

夹指位置可用 `g = robot.gripper_geometry('both', cams=['head', 'left_wrist', 'right_wrist'], render=True)` 查询。返回两臂模型几何及各相机像素投影，最多附一张多视角拼图。无左基座外参时左臂保留 `left_base_link` 坐标且跳过投影，不混用 world。标记是模型估计，不证明接触、抓取成功或碰撞安全。详见 [通用夹指几何工具](README_gripper_geometry.md)。

## 外参来源与配置

[`config/default.json`](../config/default.json) 中 `backends.sdk.left_front_extrinsics_path` 已指向 [`left_front_candidate.json`](../calibration/left_front/left_front_candidate.json)，路径相对于配置文件。只在 `--arms both` 时加载，启动日志打印合成的 `left_base_pose` 和来源。

- 右基座到前相机：[`base_extrinsics.json`](../aloha_piperx/agx_arm_urdf/piper_x/urdf/base_extrinsics.json) 的 `fixed_cameras.head.T_base_camera`。
- 左基座到前相机：本次共视标定的 `T_left_base_camera`。
- 左腕手眼：同一共视标定结果中嵌入的 `hand_eye.T_flange_wrist` 快照，避免源手眼文件后来被修改而改变链路。
- 右腕手眼：沿用 `wrist_extrinsics_path` 和 `clearance_source` 的既有设置。

可用 `--left-front-extrinsics-path PATH` 替换左侧结果，`--base-extrinsics-path PATH` 替换右侧基准外参。显式 `--left-base-pose X Y Z ROLL PITCH YAW` 优先于自动合成，单位米/度，旋转为外在 xyz。需要恢复旧的两臂独立坐标模式时传 `--left-front-extrinsics-path ""`；此时相机点不能直接用于左臂目标，除非同时显式给出有效的 `left_base_pose`。

程序检查变换合法性、相机 frame、左右臂标识和约定；使用前相机序列号 `263122071304`，并按旧文件对应同一固定前相机的安装关系组合。运行时左腕几何需要连接左臂、加载左腕手眼、RGB CameraInfo 和当前关节；深度测点还需要左腕 depth CameraInfo、depth_to_color 和原始深度。缺少几何输入时仍能看 RGB，不能据此得到空间点。

本次左前外参为 `candidate_fit_only`，14 组拟合的最大残差为 **23.75 mm / 2.58°**，没有独立验证；任务卡 `frame_calibration` 保留此状态、残差及来源。坐标链路已接通不代表绝对定位精度已验证，也没有增加桌面、自碰撞或双臂碰撞检测。

## 深度输入中断

Agentic 按相机丢弃缺失或超过 `max_camera_age`（默认 0.55 秒）的深度；其他相机的测点、RGB 观察、已知平面投影和运动预览仍可使用。查询故障相机的深度时返回 `xyz=None`，`warning` 给出话题及接收超时信息，不会沿用旧深度。三路 RGB 的时效检查继续生效。Direct、`--check-inputs` 和外参比较仍要求完整且新鲜的深度输入。

Agentic 单臂或双臂运动中出现 RGB 超时，会中断剩余轨迹下发，最多等待 2 秒让相机输入恢复；期间不继续发送轨迹点。恢复后重新读取已连接机械臂的实测状态，清除旧规划起点和缓存目标姿态，记录 `camera_motion_interrupted` 事件，并以 `RobotError: Motion interrupted` 中断当前 Python 单元，将实测状态交给模型。模型应重新看图、确认状态后规划，旧轨迹不自动续跑。中断前的运动耗时仍计入动作步数，恢复等待时间不计入。等待超时、反馈读取失败以及 CAN 等其他执行故障仍会结束任务。此恢复只处理明确的相机超时异常，不通过错误文本猜测。软件 `pause()` 不是硬件急停，最后已经发送的硬件命令仍可能完成。修改后重启任务进程生效。

若出现 `Depth stream start failure`，这是 RealSense 驱动报告的深度流启动故障，需要检查相机与驱动。`ros2 topic hz /camera_r/depth/image_rect_raw` 可查看右腕深度接收频率；前相机、左腕对应替换为 `camera_f`、`camera_l`。软件容错不会修复物理深度流。深度不可用时，Agent 只能使用其他有依据的定位方式，不能自行假定纸面或桌面高度。

## 相关代码

| 文件 | 职责 |
| --- | --- |
| [`tools/frame_calibration.py`](../tools/frame_calibration.py) | 读取外参、合成左右基座、保存来源 |
| [`tools/run_sdk.py`](../tools/run_sdk.py) | CLI、两臂连接、三路 RGB-D 几何输入 |
| [`agentic/vision.py`](../agentic/vision.py) | 三相机位姿、深度对齐、两臂像素遮罩 |
| [`agentic/gripper.py`](../agentic/gripper.py) | 通用双臂夹指几何报告和投影标记图 |
| [`agentic/tools.py`](../agentic/tools.py) | world 状态、左臂目标逆变换、规划与执行 |
| [`tools/dual.py`](../tools/dual.py) | 双臂轨迹配对、速度检查和下发 |
| [`tests/test_dual.py`](../tests/test_dual.py) | 无硬件的坐标组合、投影、左臂逆解与模拟 CAN 检查 |
