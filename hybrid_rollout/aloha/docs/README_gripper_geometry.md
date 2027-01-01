# Agentic 夹爪几何查询与投影标记

`robot.gripper_geometry()` 是 Agentic 的只读工具，适用于抓取、放置、插入、推拉等任务，不绑定物体类别或任务流程。它将实测关节角、夹爪开口与 Piper-X 夹指模型组合，返回几何估计；按需把估计位置投影到当前 RGB 图像。调用不会使能或移动机械臂，在 `--no-execute` 模式也可使用。

## 调用方式

以下代码在 Agentic 的 Python cell 中运行。`both` 表示所有已连接机械臂；只连接右臂时返回右臂。

```python
# 仅查询数据：不读取相机，不生成图片。
g = robot.gripper_geometry('both')
for side, arm in g['arms'].items():
    print(side, arm['frame'], arm['tcp_xyz_m'], arm['opening_measured_m'])
    for name, finger in arm['fingers'].items():
        print(name, finger['tip_center_xyz_m'], finger['lowest_surface_xyz_m'])

# 查询几何和投影，并附一张前相机标记图。
g = robot.gripper_geometry('both', cams='head', render=True)
print(g['views']['head']['status'], g['views']['head']['warnings'])

# 查看指定夹爪在两个视角中的投影：拼成一张图，减少图片数量。
g = robot.gripper_geometry('right', cams=['head', 'right_wrist'], render=True)

# 单相机可裁剪并放大；返回的 uv 仍是原始整幅图的像素坐标。
g = robot.gripper_geometry('right', cams='head', render=True,
                          crop=(200, 100, 600, 400), zoom=2)

# 需要投影数据而不需要图片时，不传 render=True。
g = robot.gripper_geometry('left', cams='head')
print(g['views']['head'])
```

`arm` 支持 `left`、`right`、`both`，默认 `right`；显式请求未连接的臂会报错。`cams` 支持相机名、别名、列表或 `all`。不指定 `cams` 且 `render=False` 时只读反馈；`render=True` 默认选择 `head`。多个视角最多附一张拼图。缺少投影标定时仍返回几何数据及原因，不附无效投影图。

## 返回数据

返回值是普通字典，所有三维位置单位为米，方向是单位向量，不使用手动指定的桌面或物体高度。

| 字段 | 含义 |
| --- | --- |
| `sample_id` | 本次查询编号；图片说明中带有相同编号 |
| `query_started_monotonic_s` / `query_finished_monotonic_s` | 本地查询起止时间，不是相机曝光时间 |
| `hardware_synchronized` | 当前为 false，RGB 与反馈未硬件同步 |
| `model` | 模型来源、边界定义及标定状态；`contact_pads_calibrated=false` |
| `arms[side].frame` | 该臂全部三维点和方向所属的坐标系 |
| `arms[side].joints_rad` | 本次快照中的实测关节角 |
| `arms[side].opening_measured_m` / `opening_model_m` | 实测开口及模型使用的开口；若反馈在模型允许的容差内略超范围，模型裁到 0～0.1 m 并警告 |
| `arms[side].tcp_xyz_m` | Agentic 运动控制点。公共配置 `motion.tcp_offset_z_mm` 默认为 `"auto"`，取两指指尖中心的中点（沿 link6 +Z 约 142.44 mm）。填数字 `66` 可恢复旧控制点。Direct 不受影响。 |
| `arms[side].approach_direction_xyz` / `closing_axis_xyz` | link6 的 +Z 接近方向和 +X 闭合轴在返回坐标系中的方向 |
| `arms[side].fingers[name].tip_center_xyz_m` | 夹指局部 Y 最大端 1 mm 切片内网格顶点的平均位置，模型前缘位于 link6 +Z 方向 142.5 mm 处 |
| `tip_outline_xyz_m` | 夹指网格最远端 1 mm 切片的凸边界，不是夹持垫边界 |
| `bounds_corners_xyz_m` | 包围整个夹指的模型局部包围盒经变换后的八个顶点，连线索引见 `model.bounds_edges` |
| `lowest_surface_xyz_m` / `highest_surface_xyz_m` | 按当前坐标系 Z 方向，从变换后的完整夹指网格选出的最低/最高点 |
| `closing_direction_xyz` | 该根夹指减小开口时的运动方向 |
| `views[cam]` | 投影状态、图像编号、原图尺寸、投影像素及警告 |
| `images_attached` | 附加图片数，0 或 1 |
| `warnings` | 模型、采样及反馈范围限制 |

夹指名是 `gripper_link1` 和 `gripper_link2`，图上标为 F1/F2；L/R 前缀表示机械臂。它们是固定身份，不能永久解释为上指或下指。某些姿态下两指处于相同高度。

有左基座外参时，两臂均使用 `right_base_link`，与相机空间点及 `goto()` 一致。缺少该外参时，左臂使用 `left_base_link`，右臂仍使用 `right_base_link`；工具保留左臂局部几何，跳过其相机投影并说明原因，不混用坐标。

`views[cam].arms[side]` 包含 `tcp_uv`、`approach_arrow_uv` 和每根夹指的 `tip_center_uv`、`tip_outline_uv`、`bounds_corners_uv`、`lowest_surface_uv`、`highest_surface_uv`、`closing_arrow_uv`。像素按 `(u,v)` 表示；相机后方或画外的点为 null/None，相关边可能不绘制。`status=available` 只表示能进行投影，不代表夹指在视野内或未被遮挡。

## 标记图的含义

黄色 TCP 标记及箭头表示控制点和 link6 +Z 接近方向；F1/F2 使用不同颜色，短箭头表示各自闭合运动方向。虚线表示完整夹指的包围盒和末端切片轮廓。图像保留实际 RGB 内容，标注 `MODEL PROJECTION` 和相机名称。所有标记均由模型计算，不是视觉检测结果，不自动推断接触、碰撞间隙或抓取成功。

投影使用 RGB 内参、已加载的相机外参和同一次关节快照。RGB 的非零 `plumb_bob` / `rational_polynomial` 畸变使用 CameraInfo 系数；不支持的非零畸变返回 unavailable。无需深度，深度缺失不会单独阻止投影；RGB 采集仍执行既有时效检查。没有标定的视角返回 unavailable，不能通过猜测相机位置画标记。

## 使用与验证

在机械臂稳定后查询，先比较图上的指尖和轮廓是否与真实夹指一致；运动后重新查询。固定前相机适合与腕相机交叉检查。同侧腕相机与夹爪共用运动链，投影吻合不能独立证明绝对世界位置准确。

本工具不提供经过实测标定的接触面、物体分割、纸面估计、力觉或抓取判定。使用者仍需定位目标，判断目标是否进入有效夹持区域，并通过物体实际运动确认抓取。模型包围盒会包含空区域，最低点也不一定属于夹持面，不能用它们直接决定盲目下降量。

一次有相机的查询复用同一批图像与同一份关节/开口快照来计算几何、腕相机姿态及标记，避免查询内部二次刷新；它不保证 RGB、深度和 CAN 的硬件同步。查询编号是软件编号，不是曝光时间戳。

修改接口或提示词后重启任务。可用只读检查脚本查看前相机标记图，不调用 Codex，也不发送运动：

```bash
python -m hybrid_rollout.aloha.run --policy agentic --arms both --no-execute \
  --script hybrid_rollout/aloha/scripts/inspect_gripper.py
```

仅连接右臂时去掉 `--arms both`。需要正常的启动检查、CAN 反馈和 RGB 输入。返回字典及图片保存在常规 Agentic 记录与 UI 中。

## 实现位置

| 文件 | 职责 |
| --- | --- |
| [`tools/gripper_geometry.py`](../tools/gripper_geometry.py) | 夹指网格、末端轮廓、包围盒、极值点和闭合方向 |
| [`agentic/gripper.py`](../agentic/gripper.py) | 双臂几何报告、相机投影和标记图绘制 |
| [`agentic/vision.py`](../agentic/vision.py) | 返回图像及构建相机时使用的同一份反馈快照 |
| [`agentic/tools.py`](../agentic/tools.py) | 只读接口、参数校验、采样与图片附加 |
| [`aloha_proxy.py`](../vendor/HexaShell/hexashell/real/aloha_proxy.py) | 持久 Python worker 中的 `robot.gripper_geometry` |
| [`tests/test_gripper_geometry.py`](../tests/test_gripper_geometry.py) | 模型几何、坐标系、投影与持久 worker 的离线验证 |
