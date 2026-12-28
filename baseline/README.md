# VLFM 在 Habitat 中怎样导航

这里按 [Yokoyama 等人的 VLFM 原文](https://arxiv.org/abs/2312.03275)和 [VLFM 上游版本 584ed560](https://github.com/rai-opensource/vlfm/tree/584ed56008754fde7997d904983607def8328322)介绍仿真导航。VLFM 的全称是 *Vision-Language Frontier Maps*，发表于 ICRA 2024。它解决的任务叫目标物体导航（ObjectNav）。机器人从陌生室内的一个起点出发，只知道要找的类别，例如沙发。它必须自己找到可停靠位置并发出停止动作。

## 跟着一个找沙发的回合读代码

```mermaid
flowchart TD
    A["接收画面、深度与位姿"] --> B["更新地图与目标检测"]
    B --> C{"目标地图有候选点吗？"}
    C -->|"有"| D["走向候选点"]
    C -->|"没有"| E["给可探索的前沿打分"]
    E -->|"有前沿"| F["走向选中的前沿"]
    E -->|"无前沿"| S["提议停车"]
    D -->|"靠近目标或控制器提议停车"| S
    D -->|"继续移动"| A
    F -->|"继续移动"| A
    F -->|"控制器提议停车"| S
    S --> G["原版提交 STOP，接入版先判断一次能否恢复"]
```

图中省略了开局环视和回合动作上限。下面四步对应一次导航中会遇到的决策。

**1. 先看四周。** [HM3D 配置](config/experiments/vlfm_objectnav_hm3d.yaml#L56)选用 `HabitatITMPolicyV2`。[观测适配](vlfm/policy/habitat_policies.py#L121-L154)将类别编号映射到检测名称，例如沙发对应 `couch`。初始化时通常左转 12 次，每次 30°。机器人持续获得彩色图、深度、相对位置和朝向。

**2. 还没看到沙发，往哪里找？** [障碍图](vlfm/mapping/obstacle_map.py#L55)用深度更新可通行空间。已探索区域和未知区域的交界叫前沿。比如走廊有两个门口，机器人可以选择先看哪一边。[图文匹配](vlfm/policy/itm_policy.py#L191-L207)用 BLIP-2 给当前视野和含目标类别的文字计算相似度。[价值图](vlfm/mapping/value_map.py#L100)把这些分数放回空间，[探索策略](vlfm/policy/itm_policy.py#L64-L119)据此前往有希望的前沿，同时考虑上一目标与路径循环。

**3. 看到疑似沙发，走向哪个点？** [检测](vlfm/policy/base_objectnav_policy.py#L221-L241)和[入图](vlfm/policy/base_objectnav_policy.py#L281-L349)将框、分割掩码和深度转成目标点云。在本实验六个类别中，YOLOv7 提供检测，同类分数达到 0.8 后由 MobileSAM 分割。[目标地图](vlfm/mapping/object_point_cloud_map.py#L32-L109)选出候选位置，[PointNav](vlfm/policy/utils/pointnav_policy.py#L88)根据相对距离、方向和深度给出下一步动作。

**4. 为什么会停车？** [原策略的动作循环](vlfm/policy/base_objectnav_policy.py#L106-L151)在初始化、探索和目标导航之间切换。靠近估计目标点时，策略可直接提议 STOP，PointNav 也可自行输出 STOP。探索时若没有前沿，同样可能停车。最终由[评估循环](vlfm/utils/vlfm_trainer.py#L164-L211)将返回的动作交给环境。

### 两种距离不能混用

- **0.90 米**用于控制器判断是否靠近估计的地图目标，见 [`_pointnav`](vlfm/policy/base_objectnav_policy.py#L243-L279)。
- **0.10 米**用于本实验的任务判分。执行 STOP 且到最近合格目标视点的测地距离小于这个阈值才算成功。视点来自评测数据，策略不能拿它来选择行动。

例如，机器人已靠近一件外形像沙发的家具，控制器可能发出 STOP，但那个位置可能离真正的合格视点很远。本研究考察这一步有没有更好的行动，以及改路可能损失多少原本会成功的回合。

## 代码出处与范围

`baseline/` 的 [47 个上游文件](SHA256SUMS)从提交 `584ed56008754fde7997d904983607def8328322` 的 Git 对象提取，保留原始字节、版权声明和 [MIT 许可](LICENSE)。本中文导读及校验清单由本项目添加。目录包括 HM3D 仿真入口、配置、地图、策略、控制、测量、感知服务与依赖描述，省略 Spot 真机、其他仿真平台、CI 和外部权重。

原始实验的 A 是本地 VLFM 复现。此目录展示可公开定位的上游参考代码。历史实验还使用了本地服务重试、记录与分批执行逻辑，未将旧服务器目录打包。导出的 B 目录内已将两处源码替换成恢复版，因此上面的行号以本仓库 `baseline/` 为准。
