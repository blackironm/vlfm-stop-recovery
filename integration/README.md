# 接入 VLFM

主仓库可以独立做统计与策略演示。本目录供已有 Habitat 环境的读者检查导航接入。这里保留了在线控制路径，省略原实验室的多机调度、服务管理与收件脚本。

## 上游基座

补丁基于 [VLFM 提交 584ed560](https://github.com/rai-opensource/vlfm/commit/584ed56008754fde7997d904983607def8328322)。上游代码的 MIT 声明见 [LICENSE-VLFM](LICENSE-VLFM)。基线 A 指本项目对 VLFM 的本地复现，采用 `HabitatITMPolicyV2`。比较时 A 和 B 各自独立运行，只有 B 接入恢复逻辑。

在当前仓库根目录下，使用 Linux 和一份**全新**的上游工作副本。保留另一份未打补丁的副本供基线使用。

```bash
RECOVERY="$PWD"
VLFM="$PWD/../vlfm-recovery-host"
git clone https://github.com/rai-opensource/vlfm.git "$VLFM"
git -C "$VLFM" checkout --detach 584ed56008754fde7997d904983607def8328322
git -C "$VLFM" apply --check "$RECOVERY/integration/vlfm.patch"
git -C "$VLFM" apply "$RECOVERY/integration/vlfm.patch"
```

[补丁](vlfm.patch)只接两个文件。`base_objectnav_policy.py` 在原生检测过滤之前留存 S 的候选，原生动作生成之后、环境执行之前检查拟停。`object_point_cloud_map.py` 为目标查询增加排除区域。R0 改变查询结果，保留已建点云。

## 运行条件

| 进程 | 原实验的环境记录与必需资产 |
|---|---|
| 导航 | Python 3.9.19，PyTorch 1.12.1+cu113，Habitat 0.2.4 系列。按照上游说明准备 HM3D ObjectNav、场景网格、PointNav、dummy policy 和各感知服务 |
| 感知 | 本地 YOLOv7-e6e、MobileSAM、BLIP-2 ITM 和 GroundingDINO 服务。六个任务类别映射至 COCO 名称，走 YOLO 路径，入图置信度 ≥0.8 |
| B 的视觉进程 | Python 3.10.22，PyTorch 2.4.1+cu121，Transformers 4.51.3，Accelerate、NumPy、Pillow、OpenCV。本地 Qwen2.5-VL-3B-Instruct，需支持 bfloat16 的 CUDA 设备 |

导航与视觉进程使用各自的解释器。视觉进程从本地读取权重并核对三份配置或索引文件，只将视觉塔放到显卡上。编码使用 JPEG 质量 95 的往返处理和掩码外接框裁剪。按真实图像网格投影掩码，每个合并 token 对应 28×28 像素。保留覆盖率至少 0.20 的 token，至少需要 3 个。前景平均后以 float16 传给导航侧。

## 单回合调用约定

以下是接入时的命令模板。先按上游说明在工作副本中配好数据目录和服务，指定 `GPU_UUID`、`QWEN_MODEL_DIR`、`VISION_PYTHON`、`NAV_PYTHON`、`TASK_JSON_GZ` 与 `SCENES_DIR`。两个解释器及数据路径都用绝对路径。任务文件只含所测的一条回合及其目标字典。使用相同的任务输入、种子、传感器和动作预算分别评测 A、B。

```bash
export PYTHONHASHSEED=100
export PYTHONPATH="$RECOVERY:$PYTHONPATH"
export CUDA_VISIBLE_DEVICES="$GPU_UUID"
export QWEN_MODEL_DIR
WORK=$(mktemp -d /tmp/vgh.XXXXXXXX)
export VGH_SOCKET="$WORK/vgh.sock"
export SHADOW_EVIDENCE="$WORK/evidence"

# 在独立的视觉环境启动。使用 nvidia-smi 所示的完整 GPU UUID。
"$VISION_PYTHON" -m integration.worker >"$WORK/vision.log" 2>&1 &
VISION_PID=$!
```

等待 `$WORK/vgh.ready` 出现。若未出现，先检查 `vision.log`。只有视觉进程已就绪才启动 B。每个导航进程只运行一个回合，证据目录不可复用。

```bash
test -f "$WORK/vgh.ready" && (
  cd "$VLFM" &&
  "$NAV_PYTHON" -m vlfm.run \
    habitat.dataset.split=val \
    habitat.dataset.data_path="$TASK_JSON_GZ" \
    habitat.dataset.scenes_dir="$SCENES_DIR" \
    habitat.seed=100 \
    habitat.environment.max_episode_steps=500 \
    habitat.task.measurements.success.success_distance=0.1 \
    habitat_baselines.test_episode_count=1
)
```

导航结束后用 `touch "$WORK/vgh.stop"` 通知视觉进程退出，再用 `wait "$VISION_PID"` 等待。`h_pre.jsonl` 记录拟停前缀。目标导航拟停时检查 `choice.json`、`online.json`，探索回访时检查 `s_request.json`、`s_trace.jsonl`。检查日志中是否有编码失败或输入回退，成功与 SPL 以 Habitat 终局为准。

**已检查的范围**为补丁在指定文件上的应用、源代码解析、离线决策和匿名结果复算。原始导航使用本地受控的 VLFM 环境。此处的独立模板尚未重新做 GPU 端到端验证，也未封装场景、服务权重或完整依赖镜像。
