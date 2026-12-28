# 接入 VLFM

主仓库可以独立做统计与策略演示。本目录供已有 Habitat 环境的读者检查导航接入。这里保留了在线控制路径，省略原实验室的多机调度、服务管理与收件脚本。

## 原版和接入版对照

补丁基于 [VLFM 提交 584ed560](https://github.com/rai-opensource/vlfm/commit/584ed56008754fde7997d904983607def8328322)。上游代码的 MIT 声明见 [LICENSE-VLFM](LICENSE-VLFM)。基线 A 指本项目对 VLFM 的本地复现，采用 `HabitatITMPolicyV2`。比较时 A 和 B 各自独立运行，只有 B 接入恢复逻辑。

| 位置 | 原版参考 | 接入后的完整源码 | 差异 |
|---|---|---|---|
| 主循环 | [生成原生动作](../baseline/vlfm/policy/base_objectnav_policy.py#L120-L151) | [首次拟停分流](overlay/vlfm/policy/base_objectnav_policy.py#L126-L174) | 先得到原策略动作，在提交给环境之前决定是否替换 |
| 历史候选 | [检测及过滤](../baseline/vlfm/policy/base_objectnav_policy.py#L221-L241) | [过滤前留存](overlay/vlfm/policy/base_objectnav_policy.py#L247-L269) | S 能用到低于原生入图阈值的同类框 |
| 点云查询 | [按目标类别选点](../baseline/vlfm/mapping/object_point_cloud_map.py#L77) | [为 R0 增加排除范围](overlay/vlfm/mapping/object_point_cloud_map.py#L77-L110) | 排除范围作用在查询结果，原点云保留 |

两个完整接入文件都由 [vlfm.patch](vlfm.patch) 作用到上游源码生成。新增逻辑集中在 [recovery](../recovery/) 中。最直接的阅读顺序是 [原生提议](../baseline/vlfm/policy/base_objectnav_policy.py#L130-L138) → [拦截位置](overlay/vlfm/policy/base_objectnav_policy.py#L154-L161) → [目标分支](../recovery/observer.py#L505) 或 [探索分支](../recovery/history.py#L67) → [提交动作](../baseline/vlfm/utils/vlfm_trainer.py#L211)。

## 离线生成两套可比源码

在仓库根目录运行。只需 Python 3.10 及以上的标准库，解压 ZIP 后也能用。脚本检查上游摘要，按清单复制文件，输出目录已存在时会停止。

```bash
python integration/prepare.py
```

- `runs/hosts/A/` 是上游仿真参考，`runs/hosts/B/` 是接入后的独立副本，含恢复模块、冻结头与视觉进程。两者都保留上游原始许可证。需要自选位置可以运行 `python integration/prepare.py 目标目录`。
- 可直接在编辑器中比较两个 `vlfm/` 子目录，或运行 `git diff --no-index runs/hosts/A/vlfm runs/hosts/B/vlfm`。Git 发现差异会返回 1。
- 这两套源码用于检查算法接口。实验统计对应当时的本地复现环境，另含多进程调度、服务互斥、重试和收件记录。这里没有重新生成那些服务器配置。

## 运行条件

| 进程 | 原实验的环境记录与必需资产 |
|---|---|
| 导航 | Python 3.9.19，PyTorch 1.12.1+cu113，Habitat 0.2.4 系列。见[依赖清单](../baseline/pyproject.toml)和[上游安装说明](https://github.com/rai-opensource/vlfm/blob/584ed56008754fde7997d904983607def8328322/README.md) |
| 感知 | 本地 YOLOv7-e6e、MobileSAM、BLIP-2 ITM 和 GroundingDINO 服务。六个任务类别映射至 COCO 名称，走 YOLO 路径，入图置信度 ≥0.8 |
| B 的视觉进程 | Python 3.10.22，PyTorch 2.4.1+cu121，Transformers 4.51.3，Accelerate、NumPy、Pillow、OpenCV。本地 Qwen2.5-VL-3B-Instruct，需支持 bfloat16 的 CUDA 设备 |

导航与视觉进程使用各自的解释器。视觉进程从本地读取权重并核对三份配置或索引文件，只将视觉塔放到显卡上。编码使用 JPEG 质量 95 的往返处理和掩码外接框裁剪。按真实图像网格投影掩码，每个合并 token 对应 28×28 像素。保留覆盖率至少 0.20 的 token，至少需要 3 个。前景平均后以 float16 传给导航侧。

## 单回合调用约定

以下是 Linux 单回合模板。每个工作目录需要可读取的 `data/pointnav_weights.pth`、`data/dummy_policy.pth`。可从[固定版本的上游数据目录](https://github.com/rai-opensource/vlfm/tree/584ed56008754fde7997d904983607def8328322/data)取得 PointNav，在已配置的导航环境中从工作目录运行 `python -m vlfm.utils.generate_dummy_policy` 生成占位检查点。

按上游说明配置 YOLOv7 源码、各感知模型权重和 GroundingDINO 配置。先准备好[四个服务](../baseline/scripts/launch_vlm_servers.sh)，再用同一份任务输入、种子、传感器和预算分别运行 A 与 B。任务路径需含小写 `hm3d`，以便[识别数据集](../baseline/vlfm/policy/habitat_policies.py#L110-L118)。任务文件只含一个回合及其目标字典。

下面假定从本仓库根目录开始，已设置完整的 `GPU_UUID`、`QWEN_MODEL_DIR`、`VISION_PYTHON`、`NAV_PYTHON`、`TASK_JSON_GZ` 和 `SCENES_DIR`。解释器和数据路径均使用绝对路径。先用 A 运行原版参考。

```bash
export PYTHONHASHSEED=100
export CUDA_VISIBLE_DEVICES="$GPU_UUID"
HOSTS="$PWD/runs/hosts"

run_episode() (
  cd "$1" || exit 1
  "$NAV_PYTHON" -m vlfm.run \
    habitat.dataset.split=val \
    habitat.dataset.data_path="$TASK_JSON_GZ" \
    habitat.dataset.scenes_dir="$SCENES_DIR" \
    habitat.seed=100 \
    habitat.environment.max_episode_steps=500 \
    habitat.task.measurements.success.success_distance=0.1 \
    habitat_baselines.test_episode_count=1
)
run_episode "$HOSTS/A"
```

运行 B 时，在同一个终端设置本次回合的独立工作目录，启动视觉进程。

```bash
export QWEN_MODEL_DIR
WORK=$(mktemp -d /tmp/vgh.XXXXXXXX)
export VGH_SOCKET="$WORK/vgh.sock"
export SHADOW_EVIDENCE="$WORK/evidence"

(cd "$HOSTS/B" && exec "$VISION_PYTHON" -m integration.worker) >"$WORK/vision.log" 2>&1 &
VISION_PID=$!
```

等待 `$WORK/vgh.ready` 出现。若未出现，先检查 `vision.log`。只有视觉进程已就绪才启动 B。每个导航进程只运行一个回合，证据目录不可复用。

```bash
test -f "$WORK/vgh.ready" && run_episode "$HOSTS/B"
```

导航结束后用 `touch "$WORK/vgh.stop"` 通知视觉进程退出，再用 `wait "$VISION_PID"` 等待。`h_pre.jsonl` 记录拟停前缀。目标导航拟停时检查 `choice.json`、`online.json`，探索回访时检查 `s_request.json`、`s_trace.jsonl`。检查日志中是否有编码失败或输入回退，成功与 SPL 以 Habitat 终局为准。

**已检查的范围**为补丁在指定文件上的应用、源代码解析、离线决策和匿名结果复算。原始导航使用本地受控的 VLFM 环境。此处的独立模板尚未重新做 GPU 端到端验证，也未封装场景、服务权重或完整依赖镜像。
