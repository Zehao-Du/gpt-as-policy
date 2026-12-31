# 插头插入插座：RGB／原始深度示教采集与关键帧导出

本工具先保存一条人工示教，供后续整理为 Codex 的参考上下文。默认采集前、左腕、右腕三路 **RGB 视频＋原始深度**，并订阅 RGB／深度内参和深度到 RGB 的变换；可选被动监听右臂 CAN，保存关节与夹爪反馈，以及总线上实际观察到的部分控制指令原始帧。

采集程序不调用 GPT，不创建 SDK 控制会话，不发送 CAN 帧，不使能、复位或控制机械臂。人工示教继续使用你已有的遥操作或控制程序。采集、导出和下载标注本身不会修改在线示教配置；标注文件通过第 8 节的参数或配置接入 `run.py`。

## 1. 准备相机和环境

按平常运行 ALOHA 时的方式，进入 `aloha` 环境并加载 ROS 2 及相机消息环境，例如：

```bash
source /home/agilex/miniforge3/etc/profile.d/conda.sh
conda activate aloha
source /opt/ros/humble/setup.bash
source /home/agilex/camera_ros/install/setup.bash
```

相机尚未启动时，使用现有启动脚本：

```bash
/home/agilex/users/zehao/tools/aloha/data_collect/start_cameras.sh
```

相机已经运行就不必重启。默认要求以下六路图像，RGB 支持 `rgb8` / `bgr8`，深度要求 `16UC1`：

| 视角 | 默认话题 | 输出视频 |
| --- | --- | --- |
| 前相机 | `/camera_f/color/image_raw` | `front.avi` |
| 左腕 | `/camera_l/color/image_raw` | `left.avi` |
| 右腕 | `/camera_r/color/image_raw` | `right.avi` |
| 前相机深度 | `/camera_f/depth/image_rect_raw` | `depth/front/帧号.png` |
| 左腕深度 | `/camera_l/depth/image_rect_raw` | `depth/left/帧号.png` |
| 右腕深度 | `/camera_r/depth/image_rect_raw` | `depth/right/帧号.png` |

依赖为当前 ALOHA 环境中的 `rclpy`、`sensor_msgs`、`realsense2_camera_msgs`、NumPy、Pillow、OpenCV；启用 CAN 监听时另需 `python-can`。不需要 `cv_bridge`。RGB 使用 MJPG/AVI，便于 Ctrl+C 后正常封装、按帧取图；深度使用无损 16 位 PNG，不使用有损视频编码，也不保存成只有黑白亮度的可视化图。文件可能较大，请留意剩余磁盘空间。

## 2. 开始录制

录制 RGB 和原始深度，确认六路数据与示教流程：

```bash
python /home/agilex/users/zehao/GPT-as-Policy/hybrid_rollout/aloha/scripts/record_demo.py \
  --note "插头宽壳体中部夹取，近侧一排最右插孔"
```

默认输出到脚本所在目录下的 `demonstrations/日期_时间/`，默认目标采样频率为 15 组/秒，每组包含三路 RGB 和三路深度。看到“**三路 RGB + 三路原始深度就绪，正在录制。现在可以开始人工示教。**”后再操作。

如只想沿用旧版的三路 RGB 采集，显式加 `--no-use-depth`。这时不要求深度图、CameraInfo 或 RealSense 外参消息。

也可以指定一个**尚不存在**的输出目录，避免覆盖已有示教：

```bash
python /home/agilex/users/zehao/GPT-as-Policy/hybrid_rollout/aloha/scripts/record_demo.py \
  --output /home/agilex/users/zehao/GPT-as-Policy/hybrid_rollout/aloha/demonstrations/plug_demo_001 \
  --fps 15 \
  --note "第一次完整成功示教"
```

可用 `--duration 120` 在第一组有效图像之后约 120 秒结束。自动结束、`q` 和 Ctrl+C 都不会自动把结果认定为成功。

### 可选：同时保存右臂反馈

如果示教时右臂通过 `can1` 提供 Piper-X 反馈：

```bash
python /home/agilex/users/zehao/GPT-as-Policy/hybrid_rollout/aloha/scripts/record_demo.py \
  --can-interface can1 \
  --note "人工遥操作，三路RGB和原始深度加被动CAN"
```

这里直接打开独立的 SocketCAN 接收句柄，不使用 `PiperXRobot.start()`，也不占用其 SDK 会话锁。已有控制程序继续负责动作；采集器不主动请求反馈。CAN 接口需要事先配置好。

监听的数据如下：

- `0x2A5/0x2A6/0x2A7`：六关节角反馈，按项目随附 Piper 协议转换为 rad。
- `0x2A8`：夹爪宽度反馈，转换为 m；角度模式不转换成宽度。
- `0x155/0x156/0x157/0x159`：总线上可见的关节/夹爪控制原始帧，标记为 `observed_command`。

`can.jsonl` 保存上述帧的 CAN ID、原始字节、总线时间戳和本地接收时间。`frames.jsonl` 为每组三视角附带最近一次有效的七维反馈。反馈缺失、过期或不同步时，写入状态并将 `right_feedback` 设为 `null`，视频继续采集，不用零值冒充测量值。终端每 5 秒显示反馈状态；希望得到带状态的示教时，先确认它为 `ok` 再开始。

只有总线上实际出现的这些 ID 才能被记录。笛卡尔等其他控制方式可能没有上述关节目标帧；原始命令不是完整的已执行动作轨迹，也不证明已经抓住或插入成功。本版本不自动将原始命令解码成可直接回放的动作，不做轨迹回放。

## 3. 示教过程中标记关键时刻

录制终端支持输入命令后按回车；需要另一个人标记时，可由操作者口述阶段。标记关联到当时**最近保存的一组图像**，保留标记延迟，因此建议到达关键姿态后短暂停留、立即标记。

| 终端输入 | 含义 |
| --- | --- |
| `m pregrasp 夹垫覆盖宽壳体两侧中部` | 标记闭合前姿态 |
| `m closed 保持手臂位置闭合` | 标记闭合后 |
| `m lifted 插头整体离开木托` | 标记试提成功 |
| `m aligned 三根插脚与目标孔位对齐` | 标记插入前对齐 |
| `m engaged 短距离插入后已有啮合` | 标记初步插入 |
| `m seated 插头完全坐实` | 标记插入完成 |
| `success` | 人工确认本次任务成功，标记当前帧并结束 |
| `failure` | 人工确认本次失败，标记当前帧并结束 |
| `q` | 正常结束，结果保留 `unknown` |
| Ctrl+C | 封装已录视频、保存元数据，标记采集中断 |

不必每个阶段都标记，也可以全程录制后按时间抽帧。不要用 `kill -9` 强行终止；普通 Ctrl+C 会执行保存和视频释放逻辑。没有保存第一组图像前不能标记。

## 4. 插头任务建议录什么

尽量保留当前相机安装和同一个插头、插座，完整录制一次从桌面取物到夹爪退出的成功过程：

1. 初始场景：让前相机能看清近侧一排最右边的目标插孔。
2. 闭合前：左腕能看到夹垫与宽壳体侧面中部的重叠，右腕能判断居中。
3. 闭合与试提：先保持手臂姿态闭合，再试提，清楚展示整个插头脱离木托。
4. 搬运与对齐：保持夹紧，展示插脚与目标孔位的对应及剩余间隙。
5. 插入：记录从悬空接近到孔口附近短距离插入的变化。
6. 如需后方推入：保留先获得支撑、再松夹、换位、推入的完整顺序。
7. 完成：展示插头坐实，夹爪退出后插头仍留在目标位置。

自然发生的失败和修正也可以保留，但应明确标注，比如 `m miss_high 闭合位置偏高，未夹住壳体`，随后标记张开、降低和成功重抓。不要把失败画面标成正确抓取。

## 5. 文件结构与时间对应

```text
plug_demo_001/
  metadata.json        # 任务、备注、采集参数、人工结果、数量及跳过统计
  front.avi
  left.avi
  right.avi
  depth/
    front/000000.png   # 单通道 uint16 原始深度计数，0 仍为无效
    left/000000.png
    right/000000.png
  calibration.json     # 相机参数历史版本；仅启用深度时存在
  frames.jsonl         # 每行对应三段视频中相同 frame_index 的图像
  markers.jsonl        # 人工标记及其 frame_index
  can.jsonl            # 仅启用 --can-interface 时存在
```

`frames.jsonl` 中：

- `frame_index` 从 0 开始，是视频解码帧号；三路使用同一个索引。
- `t_s` 是前相机图像本地接收时刻相对会话创建的单调时间，单位秒；包含启动等待时间。
- `cameras` 分别记录六路图像的 ROS 原始时间戳、接收时间、坐标系名称和消息序号；`front_depth/left_depth/right_depth` 为深度流。
- `source_skew_s` 是所有启用图像流的 ROS 时间戳最大差。
- `depth` 保存每路原始深度 PNG 的相对路径、深度比例 `scale_m`、无效值和有效像素比例 `valid_fraction`。
- `calibration_revision` 指向 `calibration.json` 中本组采集时已收到的相机参数版本；尚未收到参数时为 `null`。
- `right_state` 为可选 CAN 反馈；它与图片按本机接收时刻近似对应，并非硬件同步。

软件以最新前相机 RGB 帧为参考，选择其余启用图像流缓存中 ROS 时间戳最近的帧。默认六路最大时间差不超过 80 ms、接收年龄不超过 0.5 秒，同一路图像不重复写入。配对失败时跳过整组并计数；连续 15 秒没有可用配对时停止并保存错误原因及已有数据。要求相机 ROS 时间戳有效且使用可比较的时钟。时间配对不代表深度与 RGB 已逐像素对齐。

视频是固定帧率容器；一旦采样或同步发生跳过，**播放器时间不等于真实采集时间**。后续关联状态和提取关键帧应以 `frames.jsonl` 的 `t_s`、`frame_index` 为准，不应只使用“视频秒数 × fps”。要看真实帧数、丢弃情况和反馈可用率，请检查 `metadata.json`。

### 原始深度的读取与相机参数

深度 PNG 保留原始 16 位数值，不裁剪到显示范围、不填补空洞；输入为大端或带行填充时先正确解码，再无损保存数值。读取时必须保留位深：

```python
import cv2
import numpy as np

raw = cv2.imread("depth/right/000000.png", cv2.IMREAD_UNCHANGED)
assert raw.dtype == np.uint16
valid = raw != 0
depth_m = raw.astype(np.float32) * 0.001  # 实际使用 frames.jsonl 中该图的 scale_m
```

默认 `--depth-scale-m 0.001`，即一个计数为 1 mm，与当前项目一致。这是显式配置的换算假设，不是从相机自动查询的结果；相机单位不同时需要修改。比例只决定后续米制换算，不改写 PNG 中的原始计数。全零深度图也会保存，其 `valid_fraction` 为 0，不会伪造有效值。

脚本按所选图像话题的命名空间订阅各相机的 `color/camera_info`、`depth/camera_info` 和 `extrinsics/depth_to_color`。保存图像尺寸、畸变模型与系数、K/R/P、ROI、光学坐标系，以及深度到 RGB 的旋转和平移。旋转按驱动消息的列优先数组保存，平移单位为米，约定为 `p_rgb = R @ p_depth + t`。参数变动时新增版本，常规 CameraInfo 时间戳变化不会重复存一份参数。

这些是驱动提供的相机内部参数和深度/RGB 相对变换，不包含机器人基座或法兰到相机的手眼外参，也不代表标定准确性已验证。

相机参数未收到时仍保留六路图像，停止时会提示缺失项，并在 `metadata.json.missing_calibration` 中列出；补齐几何计算所需参数后才能可靠地反投影和跨坐标系换算。脚本不会凭空生成内参或变换。

## 6. 导出示教关键帧

停止录制后，默认导出所有人工标记对应的时刻，同一帧多次标记会合并。每个时刻默认导出三路 RGB JPEG、对应的原始深度 PNG（如果录制时启用），以及一个可编辑的清单。相机参数文件也会复制到导出目录：

```bash
python /home/agilex/users/zehao/GPT-as-Policy/hybrid_rollout/aloha/scripts/extract_demo.py \
  /home/agilex/users/zehao/GPT-as-Policy/hybrid_rollout/aloha/demonstrations/plug_demo_001
```

输出为该示教目录下的新建 `keyframes/`。不覆盖已有目录；重新导出时加 `--output 新目录`。

没有标记时，先按间隔导出粗选图：

```bash
python /home/agilex/users/zehao/GPT-as-Policy/hybrid_rollout/aloha/scripts/extract_demo.py \
  /path/to/plug_demo_001 --every 3 --output /path/to/plug_demo_001/rough_keyframes
```

也可以根据 `frames.jsonl` 的会话 `t_s` 指定时刻，只选左腕和右腕：

```bash
python /home/agilex/users/zehao/GPT-as-Policy/hybrid_rollout/aloha/scripts/extract_demo.py \
  /path/to/plug_demo_001 --times 12.5 18.2 35.0 --views left right \
  --output /path/to/plug_demo_001/selected_keyframes
```

指定时刻必须位于已录帧的真实时间范围内，脚本选择距离最近的已保存帧。`--times` 和 `--every` 二选一，均未指定时使用标记。

导出目录包含各视角图片和 `demonstration.json`。清单保存原图帧号、时间、标签、可选反馈和图片相对路径；`depth` 字段指向导出的 16 位 PNG，`calibration_file` 和每帧的 `calibration_revision` 可追溯对应参数。使用 `--views left right` 时只导出这两个视角及其深度。旧版只录 RGB 的示教仍可导出，深度字段为空。原始深度不会自动变成模型图片附件，接入 Codex 时再生成与运行端相同的可视化图。清单还预留：

```json
{
  "action_to_next": "保持手臂姿态，闭合夹爪；随后做一次短距离试提",
  "observed_result": "试提后插头整体离开木托，随夹爪移动"
}
```

请按实际视频填写这两个字段。`action_to_next` 描述从当前关键帧到下一个关键帧的操作，最后一帧可留空；`observed_result` 描述该操作在后续画面中的结果。没有测量依据时不要填写精确距离、夹持力或“已经成功”。

第一条完整示教先挑 4～6 个关键时刻即可，优先保留“闭合前、试提后、插入前对齐、完成”。完整视频保留，后续可以按阶段和视角减少在线输入图片数量。

### 录制后用浏览器粗选和标记

先用上面的 `--every 2 --output /path/to/示教目录/rough_2s` 导出候选时刻，再生成浏览页：

```bash
python /home/agilex/users/zehao/GPT-as-Policy/hybrid_rollout/aloha/scripts/review_demo.py \
  /path/to/示教目录/rough_2s
```

在文件管理器中找到该目录的 `review.html`，用浏览器打开，无需启动服务器。每个时刻同时显示前、左腕、右腕 RGB，可点击放大；旁边显示真实采集时间和原始帧号。

1. 勾选“保留这一时刻”，先选 4～8 个有明显阶段变化的时刻。
2. 填写阶段，例如“闭合前”“试提成功”“插入前对齐”“开始啮合”“完全坐实”“松夹退出”。
3. 填写“从本帧到下一张已选帧的操作”和“该操作在后续画面中的结果”，最后一张可以留空。
4. 点击“下载已选示教 JSON”，得到 `demonstration_selected.json`。
5. **把下载的 JSON 放回 `review.html` 所在的粗选目录**。浏览器通常下载到 Downloads；若放在别处，其中 RGB／深度相对路径将无法直接使用。

页面尝试在本浏览器缓存草稿，但请下载 JSON 留存。下次可用“载入上次标注 JSON”恢复本次粗选中的选择和标注。原始录制、`demonstration.json` 和深度文件不会被改写，下载结果保留所选帧对应的原始深度、反馈和相机参数引用。

如果 2 秒间隔跳过了关键的闭合或接触瞬间，根据相邻候选图的 `t_s` 缩小范围，另用 `--times` 导出更密集的时刻到新目录，再运行 `review_demo.py`。不同粗选目录的标注不能直接通过“载入上次标注 JSON”混用；应在同一组候选帧上完成一次最终选择。页面只浏览 RGB，原始 16 位深度保留给后续几何计算，不把它当成普通灰度照片显示。

## 7. 常见问题

- **缺少图像**：默认需要六路。RGB 可用 `--front-topic`、`--left-topic`、`--right-topic` 覆盖，深度可用 `--front-depth-topic`、`--left-depth-topic`、`--right-depth-topic` 覆盖；不录深度用 `--no-use-depth`。录制脚本独立使用自己的参数，不读取 `run.py` 的 `config/default.json`。
- **配对一直被跳过**：终端会显示 `missing/stale/skew/duplicate/invalid_stamp` 统计；检查相机是否停帧、ROS 时间戳是否可比较。`--max-sync-skew 0.1` 可放宽配对时间差，但应在画面运动较慢时使用并检查实际偏差。
- **CAN反馈一直 missing**：确认接口、右臂供电和已有示教程序的反馈设置；采集器不主动开启反馈流。可以先不加 `--can-interface` 录视频。
- **编码器打开失败**：确认当前 OpenCV 支持 MJPG 的 `VideoWriter`，输出目录可写且磁盘有空间。
- **提前退出或示教失败**：数据仍保留，`metadata.json` 的 `capture_status` 和 `outcome` 分别表示采集是否正常结束、人工是否确认任务成功，两者互不替代。

离线自检（不连接相机、CAN 或 GPT）：

```bash
cd /home/agilex/users/zehao/GPT-as-Policy
python -m unittest hybrid_rollout.aloha.tests.test_demo
```

## 8. 将标注好的示教接入 Codex

`GPTDirectPolicy` 支持 `--demonstration-path` 指定 `demonstration_selected.json`。SDK 和 ROS 的 direct 模式都支持；ROS hybrid 审核模式不使用这个输入。

当前 [config/direct/default.json](../config/direct/default.json) 已配置本次 6 个关键时刻的标注文件：

```json
{
  "demonstration_path": "/home/agilex/users/zehao/GPT-as-Policy/hybrid_rollout/aloha/demonstrations/20261229_202136_985536/rough_2s/demonstration_selected.json",
  "demonstration_depth": false
}
```

这两个字段位于 `tasks.plug_insert_rightmost_socket` 内，供 Direct Policy 使用。标注文件和图片在策略初始化时加载一次；更改文件后需要重启运行程序。路径或图片缺失、任务类型不匹配、关键帧时间倒序时会报错，不会静默改用其他示教。

第一版每轮附上 6 × 3 = **18 张示教 RGB**，以及阶段、操作、后续结果和可用的历史实测右臂反馈。原始深度继续保存在示教目录中，默认不作为额外附件。若需同时输入示教深度，设 `demonstration_depth: true` 或加 `--demonstration-depth`；同时要求运行端 `use_depth: true`，示教深度按与运行端相同的范围生成白近黑远、品红无效图，原始 PNG 不会修改。6 个时刻的示教会因此变为 36 张附件。

当前运行历史配置为 6 组，每组 6 张图；历史积累满后，默认共 36 张当前观测＋18 张示教图。启动第一轮只积累一组当前观测时，共 6＋18 张。图片数量会影响输入量和请求耗时，应结合实际记录判断。

请求中的示教与当前观测明确区分：

- `observations_oldest_to_newest` 和前部图片仍是当前运行的观测历史。
- `reference_demonstration.keyframes_oldest_to_newest` 是过去的示教，包含阶段、动作及其后续结果。
- `image_manifest` 对所有附件按 **1 起始编号**，注明来源、视角和对应观测或关键帧。
- 示教中的关节、开口是历史测量值，不是本轮目标，不会直接回放或替代当前 `gripper_hold_target_m`。
- 当前最新观测和反馈是动作依据。示教的成功、抓住或支撑状态不代表当前状态；阶段名为人工标注，模型仍需判断当前接触关系。

从平常运行 ALOHA 的终端，先只生成一轮提案并查看请求：

```bash
python /home/agilex/users/zehao/GPT-as-Policy/hybrid_rollout/aloha/run.py \
  --steps 1 --no-execute
```

该命令会调用模型，但不发送机械臂动作。启动日志应出现 `Reference demonstration loaded: 6 keyframes, 18 images, depth=False`。GPT UI 会在当前观测以外显示可展开的“参考示教”区域。

恢复平常的执行方式时，沿用 `run.py` 的 `execute` 配置或命令行参数。临时禁用示教可使用空路径：

```bash
python /home/agilex/users/zehao/GPT-as-Policy/hybrid_rollout/aloha/run.py \
  --demonstration-path "" --steps 1 --no-execute
```

长期禁用则将 `tasks.plug_insert_rightmost_socket.demonstration_path` 设为 `null`，并保持 `demonstration_depth: false`。切换到其他任务时只加载对应任务下的示教。
