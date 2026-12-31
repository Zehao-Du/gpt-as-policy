# 独立 pyAgxArm 测试工具

从这个目录运行。真机环境需要安装官方 SDK 和 HDF5 读取包。工具使用当前 Python 正常解析已安装的依赖，可以把整个目录单独复制出去。

```bash
python -m pip install -r requirements.txt
```

先跑模拟夹爪和 Jog。

```bash
python run.py --demo gripper --side right
python run.py --demo jog --side right
```

本机接口默认使用左臂 `can2`、右臂 `can1`，真机回放在预览结束后自动检查所选侧的 CAN。DOWN 的接口通过 sudo 以 1 Mbps 启用，已就绪的直接复用。只看叠图或模拟回放时跳过此步骤。可以用 `--left-can`、`--right-can` 覆盖接口名。程序查询固件并选择对应 SDK 驱动。默认机型为 `piper_x`，以现场铭牌为准，可用全局参数 `--model` 指定。启动前按现场流程断开对应主臂并退出同侧原有 ROS/CAN 控制程序。输入 `OK` 后才连接设备。程序通过文件锁避免同一用户运行多个本工具实例控制同一 CAN，原有外部控制程序仍需手动退出。

```bash
python run.py gripper --side right
python run.py --speed-percent 10 jog --side right
python run.py --speed-percent 10 jog --side right --motion l
```

夹爪输入开度毫米值。实测开度连续 0.2 秒在目标 ±1 mm 内才报告到位，等待 5 秒仍未到位会显示目标和实测开度。Jog 输入 `x 5`、`z -3` 等相对位移，使用本臂基座坐标和实测法兰姿态。默认 `move_p`，可选择 `move_l`。每条按反馈判断到位，可连续输入下一条。启动参数 `--speed-percent` 和交互指令 `speed 5` 都使用控制器百分比。无逆解、奇异点和目标超限会在终端显示，并允许重新输入其他目标。反馈丢失或到位超时会结束会话。输入 `state` 查看反馈，输入 `quit` 退出。

用 `python run.py mode status --side right` 查看当前控制和示教状态。示教录制结束后，可用 `python run.py mode switch --side right` 显式请求右臂切换到 CAN 控制。此命令仅用于已确认支持无缝切换的固件，发送模式帧后读回控制状态，不执行使能、重置或位移。切换时仍需确认机械臂稳定、周围无人。程序会拒绝在示教录制仍进行时切换。Jog 省略 `--side` 时先询问要选哪一侧。Jog 在按提示输入 `OK` 后自动检查并视情况切换到 CAN 控制，读回确认后才进入使能和控制流程。

轨迹回放可指定本机任何可读的厂商 HDF5。默认打开录制首帧与实时相机叠图，关闭后退出；纯文件检查加 `--no-preview`。模拟执行和真机执行显式添加 `--execute`。

```bash
python run.py replay /path/to/episode.hdf5
python run.py --demo replay /path/to/episode.hdf5 --execute
python run.py --speed-percent 10 replay /path/to/episode.hdf5 --playback-speed 0.5 --joint-limits clip --execute
```

用 `--joint-limits` 选择回放的机型关节限位行为。

- `strict`（默认）在回放前检查整段，任一关节指令越限就中止。
- `clip` 使用官方 SDK 按机型限位裁剪。裁剪后的关节目标用于对齐首帧、回放和末帧检查，原 HDF5 保持原样。SDK 会输出越限警告。
- `off` 跳过回放的机型限位预检与 SDK 的机型限位裁剪。SDK 基础数值范围、起点检查和真机控制器的状态检查仍然生效。

常用参数有 `--side`（执行侧）、`--start-frame`（起始帧）、`--playback-speed`（播放倍率）和 `--execute`（真机执行）。旧名 `--rate` 仍可使用。

用 `--start-frame N` 从原始数据索引 N（从 0 开始）播放至末尾。叠图、就位和回放使用同一帧，剩余时间从零计。

回放按录制时间和 `--rate` 计算播放时长。关节目标默认按 30 Hz 线性插值发送，可用 `--command-hz 50` 调整频率，或用 `--recorded-timing` 按录制帧发送关节目标。夹爪开度只在轨迹变化时发送，保留缩放后的事件时刻。固定频率下，末帧会对齐到下一个发送时刻，最多多等一个发送周期。固定频率调度落后超过一个发送周期（上限 200 ms）会停止发后续目标。

默认双臂；加 `--side right` 或 `--side left` 时，只读取轨迹、连接 CAN 和控制所选侧，只需断开该侧的主臂。缺少可靠时间戳时指定 `--source-fps`。真机回放先保留主臂连接，用现场遥操作或示教流程对齐首帧。按回车检查当前姿态是否符合就位条件，可重复检查。对齐后按终端提示结束示教、断开所选侧主臂，再输入 `OK` 开始。使能前后都会复查起点。结束时检查末帧反馈。实际跟踪速度取决于控制器。Jog 或回放中 Ctrl+C 会取消后续发送并尝试发送实测关节保持目标，保持效果需在真机确认。

### 场景预览和首帧就位

- 启动时默认打开全屏预览，对齐时按 `P` 可再打开。默认显示头部相机，可切换左右相机并调节录制首帧透明度。只加 `--preview` 而省略 `--execute` 时，可以独立预览。
- 预览复用已有 ROS 相机话题 `/camera_f/color/image_raw`、`/camera_l/color/image_raw` 和 `/camera_r/color/image_raw`。实时和录制分辨率相同时才叠加。若未运行相机，对本机 640×360 数据，可在另一终端先加载 ROS 与相机工作区环境，再运行 `bash /home/agilex/users/yixuan/data_collection/start_collection_cameras.sh 640,360,30`。
- `--start-mode safe` 是默认模式，逐臂检查：六个实测关节均处于零位 ±5° 内时，每轴距目标须在 30° 内；其余姿态允许慢速就位。确认可沿关节空间路径直接回首帧时，可选 `--start-mode direct`，取消初始角度差检查。两种模式的夹爪初始开度都不限，并继续应用所选 `--joint-limits`。程序不会规划避障路径。
- 断开所选主臂、退出相应 ROS/CAN 控制并确认后，如控制器仍处于示教状态，按 `S` 可请求切回 CAN。正在录制或执行示教时，请先用现场示教控制结束操作，再让程序重新检查。
- 首帧关节就位默认使用 SDK 3% 速度档，可用 `--approach-speed-percent` 设置。关节和夹爪到位后，按 `P` 可以再次核对场景，回车才开始轨迹回放，按 `Q` 退出。正式回放的速度档由全局 `--speed-percent` 设置，整段播放倍率由 `--rate` 设置。
- `--no-move-to-start` 仍可用于纯手动对齐，要求最大关节偏差不超过 0.1 rad，夹爪偏差不超过 5 mm。
