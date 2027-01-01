# ALOHA Piper-X：GPT 真机控制

## 快速启动

```bash
cd /home/agilex/users/zehao/GPT-as-Policy
source /opt/ros/humble/setup.bash
conda activate aloha

# 启动三路相机（aloha_camera 已运行时跳过）
/home/agilex/users/zehao/tools/aloha/data_collect/start_cameras.sh

# 给右臂上电，准备 CAN。SDK 自动连接右臂，请勿同时启动 start_arm_ros.sh
bash hybrid_rollout/aloha/scripts/prepare_can.sh
# 若输出的接口不是 can1，给下方每条命令加 --can-interface 实际接口名
python -m hybrid_rollout.aloha.run --check-inputs --no-execute
```

另开终端启动只读 UI，访问 [Agentic](http://127.0.0.1:8765/agentic) 或 [Direct](http://127.0.0.1:8765/direct)。

```bash
python -m hybrid_rollout.aloha.ui
```

检查通过后，任选一种策略预览。

```bash
# Agentic Policy
python -m hybrid_rollout.aloha.run --policy agentic --no-execute --steps 6

# Direct Policy
python -m hybrid_rollout.aloha.run --policy direct --no-execute --steps 1
```

实际执行

```bash
# Agentic Policy
python -m hybrid_rollout.aloha.run --policy agentic --execute

# Direct Policy
python -m hybrid_rollout.aloha.run --policy direct --execute
```

## 代码结构

从 [run.py](run.py) 开始阅读。它通过 [tools/configuration.py](tools/configuration.py) 合并配置和命令行参数，再根据机械臂后端进入 [tools/run_sdk.py](tools/run_sdk.py) 或 [tools/run_ros.py](tools/run_ros.py)。

### 主要目录与文件

```text
aloha/
├── run.py                      # 策略启动入口
├── ui.py                       # Direct 和 Agentic 共用的可视化入口
├── config/
│   ├── default.json            # 公共参数、默认策略和后端
│   ├── tasks.json              # Direct 和 Agentic 共用的任务目标
│   ├── direct/default.json     # Direct 参数及任务示教
│   └── agentic/default.json    # Agentic 轮数和运动限制
├── direct/
│   ├── episode.py              # 策略初始化、单轮决策和 SDK 循环
│   ├── policy.py               # 构造模型输入、解析动作段和审核混合模式动作
│   ├── prompting.py            # 组装 Direct 提示词
│   ├── prompts/                # 分段提示词及各任务的操作和抓取判断指令
│   ├── demonstration.py        # 加载并附加示教关键帧
│   ├── codex_transport.py      # 打包单轮 Codex 请求
│   └── ui.py、ui.js            # Direct 记录存储与展示
├── agentic/
│   ├── prompts/                # HexaShell 六段系统提示词和 tasks/ 下的任务指引
│   ├── episode.py              # 连接 HexaShell Episode 和本机 SDK
│   ├── gateway.py              # Codex CLI 消息、图片和工具调用
│   ├── ui.py、ui.js            # 读取和展示 HexaShell 任务记录
│   ├── trajectory.py           # 为单次 goto 生成平滑的关节指令序列
│   ├── vision.py               # 深度配准、相机几何和机械臂遮罩
│   ├── gripper.py              # 通用夹指几何报告与 RGB 投影标记图
│   └── tools.py                # 实现观察、坐标转换、运动预览和执行
├── tools/
│   ├── dashboard.py、ui_page.html  # 共用的只读 HTTP 服务和页面
│   ├── configuration.py        # 配置加载与校验
│   ├── frame_calibration.py    # 加载左前外参、合成左右基座变换和左腕手眼
│   ├── tasks.py                # 加载任务目标
│   ├── codex_transport.py      # Codex 进程、事件和用量统计
│   ├── images.py               # ROS 彩色图和深度图解码
│   ├── depth_geometry.py       # 深度反投影与指尖离桌间隙估计
│   ├── gripper_geometry.py     # 夹爪模型、指尖轮廓、包围盒和极值点
│   ├── kinematics.py           # 法兰正逆运动学
│   ├── actions.py              # 动作校验、速度限制和插值
│   ├── run_sdk.py              # SDK 后端启动与策略选择
│   ├── sdk_control.py          # SDK 指令校验和下发
│   ├── dual.py                 # 双臂轨迹配对、同步和 CAN 下发
│   ├── sdk_robot.py            # Piper-X SDK 与 CAN 通信
│   ├── run_ros.py              # ROS 后端的直接与混合控制循环
│   └── ros_arm.py              # ROS 关节反馈与命令发布
├── scripts/                    # CAN 准备、标定、工具检查和示教采集
│   ├── hand_eye.py             # 左右腕相机手眼标定
│   ├── shared_board.py         # 前相机与左腕共视标定板，求前相机到左基座外参
│   ├── eye_to_hand.py          # 备选：标定板固连左臂末端的前相机标定
│   ├── inspect_agent.py        # 单臂状态、图像和运动预览检查
│   └── inspect_dual.py         # 双臂状态、保持位姿预览和三相机几何检查
├── tests/                      # 离线测试
│   └── test_dual.py            # 双臂坐标、相机投影、逆解与模拟下发检查
├── docs/                       # 标定、双臂控制和示教操作指南
│   ├── README_hand_eye.md      # 手眼标定公共说明与右腕操作
│   ├── README_left_hand_eye.md # 左腕手眼标定
│   ├── README_left_front_calibration.md  # 前相机到左基座标定
│   ├── README_dual_control.md  # 双臂启动、统一坐标链路和外参配置
│   └── README_demonstration.md # 示教录制与关键帧导出
├── calibration/                # 本机标定采样和结果
│   ├── left_wrist/             # 左腕手眼结果
│   └── left_front/             # 前相机到左基座结果，双臂运行时从这里加载
├── demonstrations/             # 示教数据与关键帧
├── aloha_piperx/               # 机器人描述、网格和外参
└── vendor/                     # HexaShell 和第三方 SDK
```

### 两种策略如何运行

- **Direct** 每轮由 [direct/episode.py](direct/episode.py) 收集决策所需的观测，调用 [direct/policy.py](direct/policy.py) 生成动作段。SDK 和 ROS 共用单轮推理，各自负责执行循环。
- **Agentic** 由 [agentic/episode.py](agentic/episode.py) 在同一会话中逐轮接收模型的工具请求，调用 [agentic/tools.py](agentic/tools.py) 并把结果送回模型。目前仅支持 SDK 后端。
- **共用执行逻辑** 两种策略在 SDK 后端都通过 [tools/sdk_control.py](tools/sdk_control.py) 接入执行；双臂轨迹配对和下发由 [tools/dual.py](tools/dual.py) 负责。[tools/frame_calibration.py](tools/frame_calibration.py) 在策略初始化前读取外参并合成左右基座变换。修改模型可调用的工具时看 `agentic/tools.py`，修改两种策略共用的动作限制和插值算法时看 [tools/actions.py](tools/actions.py)。

### 项目文档

| 文档 | 内容与相关入口 |
| --- | --- |
| [手眼标定公共说明与右腕标定](docs/README_hand_eye.md) | [scripts/hand_eye.py](scripts/hand_eye.py) 的标定板规格、采集与求解 |
| [左腕手眼标定](docs/README_left_hand_eye.md) | 复用手眼脚本，读取左臂反馈和左腕相机 |
| [前相机到左臂基座标定](docs/README_left_front_calibration.md) | [scripts/shared_board.py](scripts/shared_board.py) 共视标定、直接拟合求解及可选验证 |
| [双臂控制与统一坐标系](docs/README_dual_control.md) | [tools/frame_calibration.py](tools/frame_calibration.py) 外参加载、双臂坐标链路和 [scripts/inspect_dual.py](scripts/inspect_dual.py) 检查脚本 |
| [示教采集与关键帧导出](docs/README_demonstration.md) | 三路 RGB-D、相机参数及可选被动 CAN 反馈的采集与导出 |
| [NVIDIA Astranomy 对真机策略的启发](docs/README_astranomy.md) | 动作空间、相机几何、会话记忆的消融结果与折纸、动态目标实验建议 |

## 策略和分级配置

### 模型和推理强度

在 [config/default.json](config/default.json) 的 `model` 中修改以下两个字段，Direct 和 Agentic 共用。

```json
{
  "codex_model": "gpt-6.3-astra",
  "gpt_reasoning_effort": "medium"
}
```

单次运行可用 `--codex-model gpt-6.3-astra --gpt-reasoning-effort high` 覆盖。将 `codex_model` 设为 `null` 或删除该字段时，Codex CLI 沿用自己的默认模型。Direct 的 API 模式单独使用 `gpt_model`，共用 `gpt_reasoning_effort`。

### 配置加载顺序

入口 [run.py](run.py) 先读取 [config/default.json](config/default.json)，再按 `--policy` 或默认 `policy` 加载对应子目录的配置。路径相对于公共配置文件所在目录解析。当前默认 `policy=direct`，**直接运行会向右臂下发动作**。预览请显式加 `--no-execute`。两种策略都不自动回零。

| 配置位置 | 用途 |
| --- | --- |
| `policy`、`arm_backend`、`task.task_type` | 选择策略、后端和任务 |
| `model`、`cameras`、`motion` | 模型连接、相机和运动参数的公共默认值 |
| `backends.sdk`、`backends.ros` | 分别配置 CAN 及 ROS 控制器 |
| [config/direct/default.json](config/direct/default.json) | 动作表示、历史长度、动作段长度、执行与停止方式 |
| [config/agentic/default.json](config/agentic/default.json) | 模型回复预算、速度及 TCP 单次位移和旋转上限 |
| `tasks.<task_type>` | 可选 `prompt` 和 Direct 专用示教参数。切换任务时只加载所选任务的配置 |

[configuration.py](tools/configuration.py) 先加载公共参数，再应用选中策略的运动覆盖值和任务设置，合入所选后端参数，最后用命令行覆盖。`--config PATH` 接受配置根目录、公共默认文件或旧版单文件配置。Agentic 模式始终需要在命令行显式给出 `--execute` 才会下发动作。

SDK 启动后先读取关节反馈，按实际 SDK 配置检查所连接机械臂的六个关节。起始姿态超限时立即报错退出，在初始化策略、请求 Codex 和使能机械臂之前停止；Agentic、Direct、预览与 `--check-inputs` 均执行此检查。报错列出左右臂、物理关节编号（J1～J6）、原有从 0 开始的字段名、实测角度、允许范围和超出角度，不自动裁剪或放宽限位。`home` 返回会话起始姿态，无法用于绕过起始超限。

## Agentic Policy

加载 ROS 2 Humble，进入 aloha 环境并按下文「共同准备」启动相机。右臂需要有 CAN 反馈，不能同时启动 ROS 机械臂控制器。以下命令从仓库根目录运行。

```bash
# 只检查相机、CAN 和正解一致性，不请求模型
python -m hybrid_rollout.aloha.run --policy agentic --check-inputs

# 用当前任务做多轮预览，会调用 Codex
python -m hybrid_rollout.aloha.run --policy agentic --no-execute --steps 6

# 换任务做预览
python -m hybrid_rollout.aloha.run --policy agentic --task-type red_cube_frame --no-execute
```

### 提示词与执行流程

Agentic 使用仓库内的 [HexaShell 运行时](vendor/HexaShell/README.md)。[六段系统提示词](agentic/prompts/) 按文件名排序加载，依次说明规则、坐标系、API、感知、操作和验证。任务卡包含 [任务目标](config/tasks.json)、机器人模型、初始位姿和预算，首轮附带三张 RGB。硬件描述按本机右臂和相机标定调整。

- [通用感知规则](agentic/prompts/04_seeing.md)要求单臂和双臂任务分别识别抓取、接触和放置位置的实际支撑面。任务卡的 `table_z` 只估计裸桌高度。模型根据 RGB 区分物体、平台或托盘和周围桌面，用 `to_world_many` 省略 `z` 分区测深，下降前说明局部高度和观察依据，检查两指与支撑面及侧壁的间隙。若不同视角的测量矛盾，先重新观察，无法确认间隙时暂停接近。
- [通用操作规则](agentic/prompts/05_acting.md)要求双臂协作时提前规划松爪和撤离。支撑臂临时让位前要明确何时、从哪里重新介入。转移支撑时先确认新支撑生效，松爪和小幅退出后分别用新图像检查物体是否跟随夹指、滑动或回弹。
- [Codex CLI 适配器](agentic/gateway.py) 逐轮发送 HexaShell 管理的消息和图片。每轮用独立的 `codex exec --ephemeral`，对话、图片窗口和摘要由 HexaShell 维护。无需模型 API key 或 URAI 服务，Codex CLI 需已登录。
- 模型可在一次回复中依次调用多个 `python` 和 `finish`。Python 运行在持久的 HexaShell 工作进程中，变量和函数跨轮保留。进程重启会清空变量。`robot.look()` 的图像随工具结果进入下一轮。
- [SDK 适配器](agentic/tools.py) 默认连接右臂，`--arms both` 连接双臂。支持 `state`、`task`、`look`、`image`、`camera`、`to_world`、`to_world_many`、`to_pixel`、`gripper_geometry`、`goto`、`gripper`、`home`、`both`、`wait`。双臂模式自动读取左前标定，将两臂位姿和三相机空间点统一到右基座；左腕空间计算使用本次标定嵌入的手眼和左臂反馈。需要相应 CameraInfo；测深还需要深度及 depth_to_color。TCP 取手指模型末端中心，姿态使用 HexaShell 的度数约定。配置与命令见 [双臂控制说明](docs/README_dual_control.md)。
- 预览允许读取和连接臂的 `goto(..., dry_run=True)`。显式启用 `--execute` 后，模型可以在一个 Python 单元内连续运动，无需逐步确认。**SDK 路径没有 URAI 的桌面、自碰撞和双臂碰撞检测。** 当前单次 TCP 位移和转角上限是 3 cm、0.2 rad。直线路径采用分段逆解和关节插值。
- 单次 `goto` 在整条关节路径上使用保形三次插值和五次时间曲线，起步和结束时平滑变速。预览与执行使用相同的 30 Hz 采样点。[config/agentic/default.json](config/agentic/default.json) 中的 `max_joint_speed`、`max_joint_acceleration` 和 `max_joint_jerk` 默认分别为 0.2 rad/s、0.5 rad/s² 和 2.0 rad/s³。程序按指令采样点的差分检查上限，超限时延长规划时间。实机运动仍受控制器和下发时序影响。不同 `goto` 独立启停，显式 `wait` 和状态读取保持原顺序。
- `--steps` 是模型回复上限，默认 100。`--budget-s` 默认 5400 秒。`--step-limit` 单独限制运动预算，每次动作按实际耗时除以 0.04 秒向上取整，在下一次调用前检查。上下文和图片窗口参数见 [agentic/default.json](config/agentic/default.json)。

首次部署在 aloha 环境安装 `httpx==0.28.1`。工作进程依赖 Linux Landlock 和 seccomp。可用以下命令在真实输入上检查工具，不调用 Codex，也不下发动作。

```bash
python -m hybrid_rollout.aloha.run --policy agentic --no-execute --script hybrid_rollout/aloha/scripts/inspect_agent.py
```

终端会打印记录目录，默认位于 `/tmp/aloha-gpt-ui-用户ID/agentic/`。查看 `prompt.md`、`transcript.json`、`cells.jsonl`、`states.jsonl`、`events.jsonl` 和 `result.json`。模型的结束报告保存在 `agent_report`，`success` 由人工判定，程序保留为 null。

### 通用夹指几何与投影

`robot.gripper_geometry()` 适用于不同任务，返回每根夹指的末端中心、末端轮廓、包围盒、最低/最高表面点和闭合方向，以及 TCP、开口和坐标系。纯数据查询不读取相机；指定相机可返回像素投影，`render=True` 附加最多一张标记图，多视角拼图输出。

```python
g = robot.gripper_geometry('both')
print(g['arms'])
g = robot.gripper_geometry('right', cams=['head', 'right_wrist'], render=True)
print(g['views'])
```

投影图标记模型几何，不自动判断目标、接触或抓取成功；轮廓不是经标定的夹持垫。一次查询共享一批 RGB 和关节快照，未硬件同步。无左基座外参时保留左臂局部几何并跳过其投影，缺少相机标定时返回原因；无需深度。接口字段、使用限制及无需 Codex 的只读检查命令见 [夹指几何查询说明](docs/README_gripper_geometry.md)。实现位于 [agentic/gripper.py](agentic/gripper.py)，检查脚本为 [inspect_gripper.py](scripts/inspect_gripper.py)。修改后重启任务进程。

### 同一帧批量测点

测量纸张角点、边缘或网格时，先收集全部像素，再调用 `robot.to_world_many`。一次调用只获取一次观测、配准一次深度并读取一次机械臂反馈，返回与输入顺序相同的 `Spot` 列表。每次查询深度只处理对应的 5×5 邻域，保留单点查询的有效值、表面边界和机械臂像素过滤规则。

以下代码由 Agent 在 Python 工具中运行：

```python
pixels = [(u, v) for v in (300, 310, 320) for u in range(500, 621, 10)]
spots = robot.to_world_many("head", pixels)
for pixel, point in zip(pixels, spots):
    print(pixel, point.xyz, point.warning)
```

支持 `head`、`left_wrist`、`right_wrist` 及原有别名，要求对应相机已标定；最多 4096 个像素，也接受 N×2 NumPy 数组。`z=已知高度` 可让整批射线与同一 world 水平面求交，不能凭空假定纸面高度。深度缺失或超时时对应点返回 `xyz=None` 并说明原因。单点 `to_world(..., pair=...)` 继续用于双视角三角化。

不要逐点循环 `to_world`，也不要每行单独发起批量查询；不同调用仍会重新获取观测。一次批量计算固定使用捕获到的同一组数据，不等于相机 RGB、深度和关节反馈已经硬件同步。运动或纸张变化后重新查询；RGB 时效检查继续生效。修改接口及提示词后需重启任务进程。

## Direct Policy

[提示词组装](direct/prompting.py) 按需加载 [Markdown 模板](direct/prompts/)。每个 [任务文件](direct/prompts/tasks/) 用独占一行的 `---` 分隔接近策略、常规抓取检查和合爪后的抓取评估，分隔线上下各保留一个空行。占位符由运行参数填充。修改提示词后重新启动进程。

每轮独立请求模型，输入前、左腕、右腕 RGB-D 和反馈，返回一段右臂动作。默认使用 SDK/CAN，模型自行选择 1 到 15 个目标，决策次数不限。

### 可选任务提示词

在 [config/tasks.json](config/tasks.json) 中用任务名作为键、目标提示词作为值。新增任务只需添加一个键值对并重启程序。Direct 会优先加载同名的操作提示词，没有对应文件时使用通用指令。Agentic 将目标写入任务卡。

```bash
python -m hybrid_rollout.aloha.run --policy agentic --task-type red_cube_bowl --no-execute
python -m hybrid_rollout.aloha.run --policy direct --task-type red_cube_bowl --no-execute --steps 1
```

| `task_type` | 任务目标 | 任务提示词 |
| --- | --- | --- |
| `red_cube_bowl` | 将红色小方块放到碗里。 | [red_cube_bowl.md](direct/prompts/tasks/red_cube_bowl.md) |
| `paper_fold_half` | 将桌上的白纸对折一次，两半对齐并形成可见折痕，折好后留在桌上。 | [Agentic 双臂折纸指引](agentic/prompts/tasks/paper_fold_half.md)，Direct 回退到[通用指令](direct/prompts/generic.md) |
| `red_cube_frame` | 拿起红色方块，放进桌上的木质方框。 | [red_cube_frame.md](direct/prompts/tasks/red_cube_frame.md) |
| `green_cup_lift` | 夹起桌上的绿色杯子并抬离桌面。 | [green_cup_lift.md](direct/prompts/tasks/green_cup_lift.md) |
| `blue_cup_pour_white_bowl` | 夹起桌上的蓝色水杯，移到白色碗边并做空杯倾倒动作；杯中没有水。 | [blue_cup_pour_white_bowl.md](direct/prompts/tasks/blue_cup_pour_white_bowl.md) |
| `cup_stack` | 按颜色区分桌上的杯子，逐个夹起并叠成一摞；叠放对齐后再松爪。 | [cup_stack.md](direct/prompts/tasks/cup_stack.md) |
| `hammer_tap_red_cube` | 拿起桌上的锤子，用锤头轻敲红色方块一次。 | [hammer_tap_red_cube.md](direct/prompts/tasks/hammer_tap_red_cube.md) |
| `spoon_scoop_green_beans` | 正对粉色勺柄夹稳勺子，从蓝色碗舀一勺绿豆并抬离碗。 | [spoon_scoop_green_beans.md](direct/prompts/tasks/spoon_scoop_green_beans.md) |
| `plug_insert_rightmost_socket` | 夹紧桌上的插头，先对齐未通电插座最右侧插孔组的凹槽，再插入；必要时用合拢夹爪顶住插头后部推入，最后留在插座中。 | [plug_insert_rightmost_socket.md](direct/prompts/tasks/plug_insert_rightmost_socket.md) |

长期切换可修改 [`config/default.json`](config/default.json) 的 `task.task_type`；单次预览新任务可在仓库根目录执行 `python -m hybrid_rollout.aloha.run --task-type plug_insert_rightmost_socket --no-execute --steps 1`。`--prompt "任务目标"` 只覆盖目标文本，接近和夹取等任务专属指令仍由 `task_type` 决定，因此切换任务类型时应设置 `task_type`。

仅在 Agentic 双臂模式下，[任务卡](agentic/episode.py)会为 `paper_fold_half` 追加折纸指引。默认由左臂翻折，右臂固定底纸，模型根据画面选择折叠方向和接触点，必要时可互换分工。右臂可临时让位，但左爪松开前要确认右臂已从上方稳住对齐的两层纸。左爪分步抽出下指、分段压痕并撤离，右臂最后放开，再检查对齐、折痕和回弹。这些步骤由提示词引导，执行前仍需确认两臂路径安全。

在仓库根目录运行双臂 Agentic 折纸任务。

```bash
# 观察与运动预览
python -m hybrid_rollout.aloha.run --policy agentic --arms both --task-type paper_fold_half --no-execute

# 执行白纸对折任务
python -m hybrid_rollout.aloha.run --policy agentic --arms both --task-type paper_fold_half --execute
```

插头任务将“最右侧”定义为固定前相机画面中插座本体的最右侧插孔组，要求先夹紧插头硬质外壳并试抬确认不打滑，再对齐插脚、插孔与凹槽。侧向夹持妨碍插到底时，先让凹槽及初步插入的插脚支撑插头，再调整为合拢夹爪顶住插头后部，沿插入轴短距离推入。每次接触推进后重新观察；完成后松爪退出，保持插头插在最右侧位置。夹爪输出仍为开度，提示词不会新增夹持力或推入力控制接口。

直接模式每轮还输入 `last_executed_gripper_target_m`（上次已执行动作段的末尾夹爪目标）和 `gripper_hold_target_m`（最近已执行合爪目标）。后者独立于图像历史及抓取判定保存，同目标搬运时保持不变，执行进一步合爪时更新，执行张开时清除；尚未记录相应动作时为 `null`。只预览、未执行的目标不会更新这两个值。实测开度比闭合目标大可能是物体阻挡夹爪，不能据此逐轮放宽目标。插头提示词要求试抬、搬运及尚无支撑的对齐阶段，每行继续使用保存的夹持目标；只有放到稳定支撑上重抓，或插座凹槽与初步插脚接合已形成可见支撑时，才允许解释依据后松爪。这是模型指令约束，程序不自动替换 GPT 输出的夹爪值。

`action_chunk_steps` 设为正整数时，一次 GPT 请求必须返回指定数量的目标；设为 `null` 时，Astra 每次自行选择 1～15 个目标，程序校验实际长度。`steps` 是 GPT 请求次数上限，设为 `null` 则不限。直接模式会先校验整个 chunk 的形状、数值、夹爪范围与相邻目标变化，再开始执行。当前 SDK GPT 目标的每关节单步变化上限是 `2 rad`；EEF 法兰平移和旋转的单步上限分别是 `0.05 m`、`0.5 rad`。这些是 GPT 相邻目标的限制；下发时，程序在关节目标间做线性插值，以 `hz: 30` 发送中间命令，并在每条命令前重读反馈。`waypoint_duration_s: 0.1` 使每个 GPT 目标至少占约 0.1 秒；如果按 `max_joint_speed: 2` rad/s 或 `max_gripper_speed: 3` m/s 算出的时间更长，就增加插值点。0.1 秒是命令下发时间，不保证机械臂在此时间内到达目标。ROS 的 `hybrid` 模式仍使用 π₀.₅ 单步动作，`action_chunk_steps` 和插值只用于 GPT 直接模式。

当前 SDK 的夹爪单步目标变化配置为 `0.2` m，ROS 直接模式为 `0.1` m；夹爪目标仍须在 0～10 cm 内，下发时同样按 `waypoint_duration_s` 和速度上限插值。

Direct 配置中的 `output_mode` 当前为 `abs_joint`，也可设为 `abs_eef` 或 `rel_eef`。在 `abs_joint` 下，每行 GPT 目标是右臂六个绝对关节角（rad）与绝对夹爪开度（m）；每次请求都附带从 [`piper_x_description.urdf`](aloha_piperx/agx_arm_urdf/piper_x/urdf/piper_x_description.urdf) 提取的 `base_link → link6` 六关节顺序、原点变换、转轴和角度限位，程序也按该 URDF 限位校验输出。基础六轴 URDF 不包含相机外参；夹爪关节与手指碰撞网格另外从 `piper_x_with_gripper_description.xacro` 读取。EEF 指 `base_link → link6` 法兰，位置用米、姿态用旋转向量（弧度），第 7 维仍是绝对夹爪开度（米）。`abs_eef` 输出基座系中的绝对法兰位置和姿态；`rel_eef` 每个目标都相对于本次请求时的同一个法兰反馈，以法兰局部坐标表示平移和旋转。代码使用 yimeng 的 Piper-X URDF 正逆解逻辑把 EEF chunk 整段转换为关节目标，再校验关节限位和速度。`max_eef_translation_step` 与 `max_eef_rotation_step` 只在 EEF 模式限制相邻法兰目标的位置和姿态变化。SDK 路径还会在启动时比较该模型和 SDK 正解；若不一致，停止 EEF 控制。ROS 混合模式仍使用原有 π₀.₅ 关节输出。

直接模式的 prompt 参考 [Astranomy Direct Policy 的结构](https://research.nvidia.com/labs/srl/projects/astranomy/) 分成机器人任务、观测、坐标与夹爪、动作表示、执行时间和停止规则；具体文字在 [`prompting.py`](direct/prompting.py)。Direct 配置中的 `observation_history` 控制每次请求包含最近多少次**决策时**观测，当前为 6：每次观测按前 RGB、左 RGB、右 RGB、前深度、左深度、右深度的顺序配对一份关节与法兰反馈；使用 `rel_eef` 时，最末一份作为相对 EEF 的锚点。这不同于论文按控制步抽取的 `t−14,t−7,t`。程序从夹爪 Xacro 和碰撞网格计算两指在 `base_link` 中的模型位置，并随每次观测发送给 GPT。当前 `use_depth: true` 使用三台相机各自的 `/depth/image_rect_raw` 16UC1 图像，按 `depth_scale_m: 0.001` 转成白近黑远、洋红无效值的伪彩图。前和左腕深度图的白／黑色标对应 ≤0.15 m／≥1.0 m；右腕深度图缩到 `right_depth_near_m: 0.05`、`right_depth_far_m: 0.45`，保留近距离层次。洋红表示无效深度。深度图与对应 RGB 的视角不一定一致，不能按像素一一对应；0.001 米/计数须以相机实际配置核对。

桌面抓取的 prompt 还要求 GPT 把整个夹爪尤其是手指纳入离桌判断：先在目标上方对齐。指尖明显高于物块时，提示一个 chunk 连续下降约 2～4 cm，自动步数模式选 3～5 个目标，避免每次只移动几毫米；估计距物块顶部约 1～2 cm 时，再改为约 0.5～1 cm 的最后下降。合爪前保持夹爪张开、水平对齐，在侧视 RGB 与深度图显示下降后仍有桌面间隙时，再主动下降约 2 cm；若间隙不足 2 cm，只下降可容许的距离并重新观察。不能只因俯视或腕部画面中物块位于两指之间就合爪；须从外部侧视图确认指腹与物块侧面在物块顶部以下有可见的竖直重叠，并留有桌面间隙。只有看到明确的接触或即将碰撞迹象才上抬；所有视角均无法判断间隙时，保持高度并侧向调整后重新观察。上述厘米数是视觉规划提示。夹爪 Xacro 中的手指滑轨原点约在法兰局部 +Z 0.1425 m，该点不是实测指尖位置。

直接模式还要求 GPT 用六路 RGB／深度图返回 `fingertip_table_relation`：`clearly_above`、`near_table`、`possible_contact` 或 `unknown`。UI 和终端会标明这是模型的定性视觉判断。前相机外参来自 [`base_extrinsics.json`](aloha_piperx/agx_arm_urdf/piper_x/urdf/base_extrinsics.json)；当前 `config/default.json` 的 `wrist_extrinsics_path` 指向已完成独立移板验证的右腕新外参，`clearance_source` 为 `new`。矩阵定义在 **RGB 光学坐标系**，所以先用 RealSense 的 `/camera_f/extrinsics/depth_to_color`、`/camera_r/extrinsics/depth_to_color` 把深度光学坐标转成 RGB 光学坐标，再换算到机器人基座。程序从两路原始深度拟合近似水平的桌面，减去 URDF 模型计算的最低手指表面高度，给出候选间隙和不确定度，并在终端、UI 和 GPT 输入中标记。新模式优先使用右腕估计的桌面高度，右腕桌面不可用时回退前相机；两路高度差超过 3.5 cm 时标记为不一致。前相机外参和指尖模型尚未独立验证，因此候选间隙仅用于观察和辅助推理，不直接触发下降。缺少 CameraInfo、depth_to_color 或可靠桌面平面时显示不可用。

合爪后的下一次决策会附带上次**实际下发**的开度变化和当前测量开度，要求 GPT 根据新图像给出 `grasp_status`：`held`、`missed_aligned`、`missed_misaligned` 或 `uncertain`。接近闭合的夹爪只提示可能落空，非零开度也不单独证明抓住；须看到物块随夹爪升起或悬空才判为抓住。尚未试探上抬时物块仍在桌上，应判为 `uncertain`；试探上抬后仍在桌上才判为落空。`missed_aligned` 时提示先张开，再保持水平对齐下降约 0.5～1 cm，重新观察侧面重叠后再合爪；`uncertain` 时只做至多 1 cm 的试探上抬并在下次决策继续判定。此判定由 GPT 根据图像和反馈作出，不是力传感器或已标定几何的独立证明。预览模式不会把未执行的合爪记为抓取尝试。

加载 ROS 2 Humble、进入 `aloha` conda 环境并启动相机后，可以从任意工作目录运行：

```bash
python /home/agilex/users/zehao/GPT-as-Policy/hybrid_rollout/aloha/run.py --no-execute --steps 1
```

命令行参数覆盖配置，例如 `--steps 1`、`--action-chunk-steps 5`、`--gpt-model NAME`、`--gpt-reasoning-effort low`、`--gpt-can-stop`／`--no-gpt-can-stop`、`--execute`。若配置里设了 `execute: true`，可用 `--no-execute` 临时只读预览。`--config PATH` 可以读取另一份 JSON 配置。`steps: null` 表示不限次数。`gpt_can_stop: false` 时，GPT 的输出格式不含 `done` 和 `stop_reason`；若返回原位保持目标，程序跳过该 chunk 后重新观察，直到 Ctrl+C 或达到 `steps` 上限。设为 `true` 时 GPT 只能在任务完成后用 `task_complete` 主动停止，输出格式没有 `no_safe_step`。GPT 每次还需返回一句 `action_reason`，说明这段动作的可见依据与目的。日志和 UI 的 Model Note 展示这句说明；旧记录没有这个字段。

| 方式 | 机械臂连接 | 启动脚本 | 推理命令 |
| --- | --- | --- | --- |
| **SDK/CAN（默认）** | AgileX SDK 直接读写右臂 CAN | 只启动相机 | `python -m hybrid_rollout.aloha.run --steps 3 --no-execute` |
| ROS | `/puppet/joint_right` 与 `/joint_right_states` | 分别启动相机、机械臂 ROS 节点 | `python -m hybrid_rollout.aloha.run --arm-backend ros --steps 3 --no-execute` |

两种机械臂控制不要同时运行。相机在两种方式下都通过 ROS 提供图像。

## 共同准备

左右腕相机手眼标定共用 `scripts/hand_eye.py`，右腕记录和公共说明见 [`README_hand_eye.md`](docs/README_hand_eye.md)，左腕采样、求解和独立验证步骤见 [`README_left_hand_eye.md`](docs/README_left_hand_eye.md)。

左腕手眼完成后，用 `scripts/shared_board.py` 同时读取前相机、左腕和左臂反馈，通过共视桌面标定板计算前相机到左臂基座外参；可直接拟合求解，也可提供独立验证组，操作见 [`README_left_front_calibration.md`](docs/README_left_front_calibration.md)。本次结果已接入 `--arms both` 的基座合成和左腕空间计算，使用见 [`README_dual_control.md`](docs/README_dual_control.md)。

三路 RGB／原始深度示教、相机参数、可选被动 CAN 反馈采集及关键帧导出见 [`README_demonstration.md`](docs/README_demonstration.md)。

在本仓库根目录运行命令，终端先加载 ROS 2 Humble 并进入 `aloha` conda 环境。启动相机：

```bash
/home/agilex/users/zehao/tools/aloha/data_collect/start_cameras.sh
```

如果 `tmux ls` 已显示 `aloha_camera`，不用重复启动。当前直接模式要求 `/camera_f`、`/camera_l`、`/camera_r` 各自的 `/color/image_raw` 和 `/depth/image_rect_raw` 持续发布，共六路图像。RGB 为 640×480 `rgb8`，深度为 640×480 `16UC1`；三台相机的启动配置为 30 Hz。若只想使用三路 RGB，可设置 `use_depth: false` 或加 `--no-use-depth`。

当前默认使用 Codex CLI。Direct 和 Agentic 都通过 `config/default.json` 的 `model.codex_home` 选择 Codex 配置目录。项目里的 `model.codex_model` 优先于该目录的 `config.toml`。`--gpt-model` 仅用于 API 模式。Direct 选择 `--gpt-transport api` 时，默认从 `/home/agilex/users/zehao/tools/api` 的 `gpt: KEY` 行读取凭据，使用 ZenMux Responses 协议（`https://zenmux.ai/api/v1/responses`）和模型 `openai/gpt-6-astra`。本机直连 ZenMux 会超时，默认通过 `http://127.0.0.1:7890` 代理；可用 `--gpt-proxy URL` 覆盖，传空字符串则使用终端环境配置。模型地址和名称可用 `--gpt-base-url URL`、`--gpt-model NAME` 覆盖。只读预览仍会调用 GPT，产生 API 用量。

直接运行后端模块时 `--steps` 默认不限次数；通过 `run.py` 启动则由配置文件决定，当前为不限次数。只读预览不会改变反馈，因此连续请求可能得到相同目标。

## 查看 GPT 输入和输出

想先看页面布局，可以在仓库根目录运行 `python -m hybrid_rollout.aloha.ui --preview`，然后打开 `http://127.0.0.1:8766/`。若当前目录已经是 `hybrid_rollout/aloha`，也可运行 `python ui.py --preview`。预览使用内置示例图像、反馈和 GPT 目标，不读取真实记录，也不连接相机、CAN 或 GPT；`--port` 可改端口。

另开一个终端，在仓库根目录启动本机页面：

```bash
python -m hybrid_rollout.aloha.ui
```

浏览器打开 `http://127.0.0.1:8765/`，默认展示最近更新的策略，通过顶部标签切换。每 2 秒刷新一次。如果推理使用了自定义 `--ui-trace-dir`，启动 UI 时用 `--trace-dir` 指向相同目录。

### Agentic

打开 [Agentic 页面](http://127.0.0.1:8765/agentic)，从任务列表选择历史记录或跟随最新任务。点击轮次可查看模型回复、Python 代码、工具参数与耗时、输出及错误，勾选「跟随最新轮次」恢复自动跟进。Step 表示累计运动计时，和模型轮次分开显示。

相机区显示截至所选轮次最近一次动作后的快照，首次动作前显示任务开始时的图片。实时反馈可能比快照更新。展开底部图片记录可查看 `robot.look()` 等工具保存的图像。任务结束且对话记录完整时，页面还会按轮次展示工具返回的图片。模型的完成报告属于自评。没有结束记录的任务也可能已被中断。

### Direct

[Direct 页面](http://127.0.0.1:8765/direct)参考 [Astranomy Overview 的 rollout 播放器](https://research.nvidia.com/labs/srl/projects/astranomy/#overview) 排列任务、六宫格相机、观测历史、调用指标和 action chunk。点观测轨道可切换每次请求内的六张图像与反馈，点目标轨道可高亮 GPT 提议的动作；观测是决策时快照，不是连续录像，动作目标不代表已执行。页面每 2 秒检查新记录，展开区保留完整请求（图像单独显示）、原始响应和费用明细。action chunk 每个目标只占表格一行，过长时在表格内滚动；关节目标相对反馈的差值可在下方展开查看（关节 rad、夹爪 m）；`usage.cost` 若存在则显示本次费用和记录合计（USD），最终金额以 ZenMux 账单为准。推理结束后仍可查看记录。API key 不会写入记录。记录保存在本机 `/tmp/aloha-gpt-ui-用户ID`，页面只监听本机；可以按 Ctrl+C 关闭页面进程，删除该目录清除记录。

## 路线一：SDK/CAN（推荐用于当前配置）

不启动 `start_arm_ros.sh`。右臂需要供电并提供 CAN 反馈；如果 CAN 接口未就绪，先运行：

```bash
bash hybrid_rollout/aloha/scripts/prepare_can.sh
```

脚本可能要求输入 sudo 密码。如果输出的接口名不是默认 `can1`，运行推理时加 `--can-interface 接口名`。只读预览：

```bash
python -m hybrid_rollout.aloha.run --check-inputs
python -m hybrid_rollout.aloha.run --steps 1 --no-execute
```

`--check-inputs` 检查六路相机图像和完整、新鲜的 CAN 关节及夹爪反馈；不调用 GPT，也不使能机械臂。

确认图像、反馈和预览目标后，短时动作测试可用 `python -m hybrid_rollout.aloha.run --steps 1 --execute`。SDK 实现会检查 CAN 反馈时效、控制器状态、SDK 关节限位和每步速度；夹爪反馈在闭合零点附近出现不超过 5 mm 的负偏差时按 0 m 处理，超出该容差则报错。显式使用 `--no-execute` 时不会使能或移动机械臂。

## 路线二：ROS 机械臂

需要额外启动机械臂 ROS 节点：

```bash
/home/agilex/users/zehao/tools/aloha/data_collect/start_arm_ros.sh
```

这个脚本可能进入 `aloha_arm` tmux 会话等待 sudo 密码。确认 `/puppet/joint_right` 持续发布后，只读预览：

```bash
python -m hybrid_rollout.aloha.run --arm-backend ros --steps 3 --no-execute
```

原有 π₀.₅ 提议、GPT 审查模式只在 ROS 路线提供。先按 openpi ALOHA 示例启动 π₀.₅ WebSocket 服务，再运行：

```bash
python -m hybrid_rollout.aloha.run --arm-backend ros --mode hybrid --host GPU_HOST --steps 3
```

在 `hybrid` 模式中，GPT 审查器也接收六路相机图像；π₀.₅ 模型本身仍按其现有接口使用前 RGB 与右腕 RGB。

旧的 `start_devices.sh` 只在显式传 `--both` 时同时启动相机和机械臂 ROS 节点，SDK/CAN 路线不要使用它。

## 离线检查

```bash
/home/agilex/miniforge3/envs/aloha/bin/python -m unittest discover -s hybrid_rollout/aloha/tests -t . -v
```

代码中复制了 yincheng 的 ROS 控制方式和 dawei 的 SDK 控制适配；运行时不依赖他们的工作目录。AgileX SDK 源码的本地副本保留 LGPL-3.0-only 许可，见 `vendor/LICENSE.pyAgxArm`。
