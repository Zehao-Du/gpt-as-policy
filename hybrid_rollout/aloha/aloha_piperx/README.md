# ALOHA PiperX 基础库与回放工具（初版）

独立目录，可复制、可 `pip install -e` 安装。导入包不会连接设备，不依赖 policy_training 或 data_collection 的 Python 模块。底层继续使用本机厂商 ROS2 驱动。

## 先运行模拟流程

```bash
/bin/bash /home/agilex/users/yixuan/aloha_piperx/run.sh replay --demo
```

可以把真实数据作为预览素材，但控制仍为模拟设备：

```bash
/bin/bash /home/agilex/users/yixuan/aloha_piperx/run.sh replay --demo --dataset-dir /home/agilex/users/yixuan/data_collection/data
```

GUI 展示每条数据的三路首尾图，选择后可调透明度对比实时画面与首帧。模拟画面明确标记，不代表读取了相机。真实模式使用 ROS 图像；选中轨迹后自动复用或启动相机，并等待实时画面。失败时可点「重试相机」。点击「打开 head 大图对齐」进入全屏，按 Esc 可以退出全屏；点底部「对齐完成 → 进入回放确认」直接打开确认弹窗。相机启动命令的 `{color_profile}` 使用所选轨迹三路记录的共同分辨率和本机配置的 30 Hz。已运行相机若尺寸不匹配，界面显示实时和记录尺寸；关闭对应的相机进程，或关闭本工具自己启动的相机，再以匹配配置重新打开。

## 真实回放

```bash
/bin/bash /home/agilex/users/yixuan/aloha_piperx/run.sh replay --dataset-dir /home/agilex/users/yixuan/data_collection/data
```

默认 `config.json` 中 `hold_verified=false`，真实运动被拦截。用户要求“空格原位停住、夹爪保持”，本版实现是冻结停止时实测关节/夹爪目标并持续发送；这不是硬件急停，也不能仅靠离线测试证明刹停距离和保持效果。需完成现场验证后再人工设置 `hold_verified=true`。本次开发未启动真实驱动或执行运动。

操作顺序：

1. 选择 episode，对照实时画面和首帧叠加；通过主臂调整姿态、摆放物体。
2. 拔掉主臂航插线，检查运动空间，点击准备并输入 `REPLAY`。
3. 启动/复用驱动，缓慢发送到首帧的关节过渡；保持当前夹爪开度。
4. 实测到位后，另行输入 `REPLAY` 确认夹爪调整至首帧开度。
5. 点击开始，默认1倍速；按可靠 `/timestamp` 相邻时间差调度。不固定为10Hz或30Hz。无时间戳时必须输入采集频率；损坏或非递增时间戳不静默替换。
6. 去起点、调整夹爪、回放中，空格暂停；只能点击“明确继续”恢复。重新准备会取消旧轨迹，不自动回零。

空格由获得焦点的 GUI 或启动终端处理，不监听其他应用的键盘。关闭窗口同样尝试暂停后释放自己启动的进程；不保证退出后硬件失能。预览叠加不检测碰撞，关节插值不规划避障路径。默认过渡速度为目标变化率0.15rad/s、夹爪0.01m/s，不代表硬件瞬时速度保证。控制循环停顿超过0.5秒会暂停，反馈过期会报错停止后续发送，反馈失效时无法可靠构造新的原位保持目标。

## 基础示例

每个主动控制示例都要求人工输入 `OK`，确认主臂航插线已拔掉；代码不能自动验证线缆状态。

```bash
/bin/bash /home/agilex/users/yixuan/aloha_piperx/run.sh read_state
/bin/bash /home/agilex/users/yixuan/aloha_piperx/run.sh gripper
/bin/bash /home/agilex/users/yixuan/aloha_piperx/run.sh jog
/bin/bash /home/agilex/users/yixuan/aloha_piperx/run.sh hold_check
```

- `read_state`：只读双臂14维关节/夹爪和接收时间，不启动驱动。
- `gripper`：输入 `left 20` / `right 0`，开度单位mm。示例限制0～70mm，但应核实夹爪实际范围。
- `jog`：输入 `left x 5` / `right z -3`，使用所选臂基座系，保持当前末端朝向。单次不超过 20 mm，上一条到位/超时后才接受下一条。当前厂商末端回调速度固定为50，不能由此接口指定低速，且不保证笛卡尔直线路径。默认 `jog_verified=false` 拦截真实 jog，现场核实后才能启用。jog 启动允许 `hold_verified=false`，此时会提示实际停止效果尚未验证。
- `hold_check`：独立现场工具，绕过 `hold_verified` 门槛，连续10秒发送启动时实测关节和夹爪目标，不规划额外位移。它只检查静态保持命令链路，不能单独证明运动中的制动效果，也不会自动修改验证标记。

末端原位回发使用 `hold_check --pose --side right`。按提示断开所选侧主臂并确认后，程序会复用已有驱动，或自动启动该侧从臂驱动。请保持从臂静止。反馈就绪后，程序把最新的 XYZ、姿态和夹爪开度作为一条 `PosCmd` 发给所选从臂，报告随后两秒的末端位置、姿态、关节和夹爪最大偏差。按空格中止后，会尝试向该侧发送当前实测关节保持目标。可用 `--demo` 预览流程。

```bash
/bin/bash /home/agilex/users/yixuan/aloha_piperx/run.sh hold_check --pose --side right
```

低偏差表明这次回发后观测到的位姿保持稳定。要判断控制器是否响应、命令位移的方向和尺度是否与反馈一致，还要结合下文的单次非零 jog 验证。

单臂 jog 可以在启动时指定 `--side left` 或 `--side right`：

```bash
/bin/bash /home/agilex/users/yixuan/aloha_piperx/run.sh jog --side left
```

按照提示只断开左侧主臂航插，输入 `OK` 确认。在交互提示输入 `x 5` 或 `z -3`，单位 mm。移动、空格停止和异常保持目标都仅发往锁定侧。如果该侧驱动已运行则复用，否则自动配置该侧 CAN 并启动对应从臂驱动。启动时 CAN 配置可能要求终端输入 sudo 密码。退出时只清理本次启动的驱动。操作右臂时把参数换成 `--side right`。可加 `--demo` 体验。

首次现场验证可用 `jog --side right --verify`。它允许在 `jog_verified=false` 时自动准备指定侧驱动，交互确认后可连续输入 2–20 mm 的移动，每条执行完成再输入下一条，quit 退出。每条都打印起点、目标和实测位移。无调速模式下，到位要求实测位置在 1 mm 内保持至少 0.2 秒。位移范围不改变厂商速度档位。验证命令不会写入配置；现场确认方向、位移和运动行为符合预期后，再决定是否设置 `jog_verified`。

启动时可添加 `--speed 3`，单位 mm/s，范围 0.1–10。指定速度后请输入整毫米位移。程序每次发送 1 mm 的目标，按设定间隔、且收到上一步到位反馈后再发送下一步。速度参数设置的是目标推进节奏，单步的瞬时速度由厂商驱动决定。该参数可与 `--verify` 同用。

模拟可在示例后添加 `--demo`。开发人员不要自动运行真实 hold_check。

## Python 公共接口

```python
from aloha_piperx import Controller, MockBackend

backend = MockBackend()  # 实机替换为 RosBackend(config)
controller = Controller(backend)
controller.arm(master_disconnected=True)
controller.prepare(positions, timestamps, speed=1.0)
# 在应用循环里频繁调用 controller.tick()；不必安装模型框架。
# state == 'await_gripper' 时人工确认后 confirm_gripper()
# state == 'ready' 时 play()
# pause()、resume()、reset() 分别暂停、显式恢复、重新准备。
```

`positions` 为 `[N,14]`，顺序左六关节、左夹爪、右六关节、右夹爪；关节rad，夹爪m；至少两帧。`timestamps` 为同一时钟下严格递增秒值；可为相对时间，内部减首值。倍率影响目标调度时间，不等于底层关节速度限制。`get_state()` / `get_images()` 在后端中提供实测状态和实时RGB画面。

本版核心是调用方 tick 的状态机，不是常驻网络机器人服务。真实后端使用后台线程接收ROS数据，应用负责持续调用tick；模型推理不能阻塞此循环。示例 `examples/policy_adapter.py` 说明接口，不负责模型预处理。未来可再在此基础上添加长驻调度进程和策略适配。

## 环境与进程

`run.sh` 用系统Python运行ROS2/Tk，读取HDF5则调用配置中的data Python，避免把Torch环境与ROS依赖混在一起。GUI需要Pillow/Tk，数据辅助进程需要numpy/h5py。launch从config的setups加载环境。

`arm_command` / `camera_command` 是外部命令数组，可替换为现场已经配置好的启动包装脚本；本库不保存或读取sudo密码。厂商默认脚本如果需要交互sudo，应先在终端准备权限或手动启动，启动失败查看 `logs/`。已有设备复用；部分设备存在时不重复启动。只清理本工具创建的进程组，不使用pkill。

## 验证边界

自动测试只使用模拟设备、合成HDF5和真实数据只读检查。硬件速度、限位、原位保持、主从断线状态、jog运动路径和真实任务成功率仍需现场验收。基础库初版没有碰撞检测、全局键盘钩子、硬件急停、统一推理服务或自动IK。
