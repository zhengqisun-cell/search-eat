# search&eat — 具身搜索机器人（MuJoCo）

一个 2D 球形/差速机器人在 MuJoCo 里**理解环境、找到目标物体**的系列实验。
从"全向无限视野自动觅食"一路演化到"有限视野 + 差速运动 + VLM 看懂场景 +
LLM 常识推理"的语义搜索智能体。

本目录按 demo 分成三个**各自独立可运行**的文件夹（每个 demo 的 `.py` 和场景
`.xml` 放在一起，相对路径/import 自洽）。演化全过程见 [开发日志.md](开发日志.md)。

## 环境

解释器用 miniconda base（`python`/`py` 不在 PATH）：

```
C:\Users\33657\miniconda3\python.exe   # Python 3.13, mujoco 3.6, openai 2.30
```

每个 demo **在自己的文件夹里**运行（场景 XML 是相对路径）。GUI 用 `mujoco.viewer`：
左拖旋转、右拖平移、滚轮缩放。

## 三个 demo

### 01 — 迷宫语义觅食 [`01_maze_object_search/`](01_maze_object_search/)
全向机器人在 5×5 迷宫里找藏在"容器"（冰箱/电视柜/柜子）里的目标。用一套
360° 深度雷达驱动：视野、占据栅格记忆、frontier 探索、BFS 绕墙、人工势场避障；
上层用 **LLM 派生的常识先验**（`priors.json`）决定先开哪个容器。
```powershell
cd 01_maze_object_search
& "C:\Users\33657\miniconda3\python.exe" main.py
# 重新生成先验（需有效 OPENAI_API_KEY）：python gen_priors.py --target "ice cream"
```
详见 [01 的 README](01_maze_object_search/README.md)。

### 02 — 旋转扫描器 [`02_rotating_scanner/`](02_rotating_scanner/)
机器人**固定在原点、只能旋转**，60° 视野。开局全扫一圈建占据栅格点云，之后
**只去消解"未解释的深度跳变"（遮挡前沿）**，扫完即停；并**指认出**哪个障碍挡住
了它看全房间（连通域分析，给障碍换色）。
```powershell
cd 02_rotating_scanner
& "C:\Users\33657\miniconda3\python.exe" scan.py
```

### 03 — 移动差速 + VLM/LLM 语义搜索 [`03_mobile_vlm_llm_search/`](03_mobile_vlm_llm_search/)
**差速（双轮）机器人**：前进时不能转、停下才能转，摄像头朝车头。目标藏在障碍的
**盲区**里，只能靠移动到侧面看见。`world_search.py` 加了语义层：给指令"找蓝/找遥控器"
+ 一条记忆，机器人**优先去对应障碍的盲区**搜（无视另一个多近）。
```powershell
cd 03_mobile_vlm_llm_search
& "C:\Users\33657\miniconda3\python.exe" search.py        # 纯几何盲区搜索
& "C:\Users\33657\miniconda3\python.exe" world_search.py  # 语义搜索（stub，无需 key）
# 真 VLM 感知 + LLM 推理（需有效 OPENAI_API_KEY）：
$env:WS_USE_VLM="1"; $env:WS_USE_LLM="1"; python world_search.py
```
- `search.py` — 移动差速搜索的底座（雷达/占据栅格/BFS/差速控制，被 world_search 复用）
- `world_search.py` — 语义搜索主程序（感知/推理接口化）
- `vlm_llm.py` — 真 VLM 第一人称感知 + LLM 推理（环境变量开关，默认走 stub）

## 关于 VLM/LLM

demo 03 的语义层**默认用 stub**（读仿真颜色 + 规则/常识表），无需联网、确定性强、
已验证。设 `WS_USE_VLM/WS_USE_LLM=1` + 有效 `OPENAI_API_KEY` 切换到**真模型**：
VLM 从机器人**第一人称**视角认障碍颜色，LLM 用世界常识推理先搜哪个盲区。行为一致，
只是感知/推理换成大模型，能泛化到任意常识关系（颜色匹配 → "遥控器在电视柜附近"）。
