# ALOHA PiperX 实现计划与已确认设计

Goal: 独立基础库和现场回放工具；不依赖训练项目或采集项目的 Python 模块。
Architecture: ROS2/模拟后端 + 纯 Python 控制状态机 + HDF5 数据读取 + Tk 回放界面。
Constraints: 不改厂商代码；开发不启动硬件；真实执行需人工断开主臂确认；保持能力尚未现场验证。

- [x] 控制器测试：起点移动保持夹爪、独立夹爪确认、倍速、暂停/显式恢复、过期反馈、清空队列。
- [x] 设备后端：ROS2 双臂状态/图像/末端、独立进程资源管理、模拟后端。
- [x] 数据层测试：从臂14维、严格时间戳或显式采集频率、首尾预览、图片路径约束。
- [x] GUI：首尾图选择、实时叠加、断主臂确认、去起点、夹爪确认、回放、空格停止/继续/重新准备。
- [x] 示例：读取状态、夹爪、XYZ jog、独立保持验证工具；文档与离线回归。

Review focus: GUI modal focus/空格、反馈失效、暂存在队列的旧动作、时间戳不可靠、启动/退出驱动所有权。

## Verification

- 19 offline unit/integration tests passed under data Python, including actual Tk mock UI.
- System Python GUI tests pass; data Python HDF5 importer test passes.
- Actual episode0:439frames, timestamp duration14.610792875s; read-only, no mutation.
- shell syntax and launcher --demo --help pass.
- No real driver, camera, gripper or robot commands executed.
- Onsite remaining: dynamic pause/hold, gripper holding, motion path/speed, driver startup permissions and camera readiness.
