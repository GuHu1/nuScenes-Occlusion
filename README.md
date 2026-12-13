# nuScenes-Permanence 数据集补全方案

项目根目录：`/data2/jhc/nuscenes-permanence`  
数据集：`/data2/nuscenes`（nuScenes v1.0-trainval）  
环境与全流程命令：见 [INSTALL.md](INSTALL.md)  
QCStyle 模型细节：见 [experts/qcs_style/README.md](experts/qcs_style/README.md)

---

## 1. 目标

基于 nuScenes v1.0-trainval 的 GT 标注，补全 8 类移动目标在遮挡/漏标期间的缺失帧，生成新的 `sample_annotation.json`。

- 保留原始所有标注；
- 新增补全标注；
- 补全目标带 `provenance` / `confidence` / `is_occluded`；
- 保持官方字段结构；
- 支持 ResWorld 后续训练/评估；
- 不做 test split，不做 traffic_cone / barrier 补全。

范围：

- train 700 + val 150；
- 8 类：car / truck / bus / trailer / construction_vehicle / pedestrian / motorcycle / bicycle。

---

## 2. 项目结构

```text
nuscenes-permanence/
├── INSTALL.md                  # 全项目安装与运行入口
├── README.md
├── configs/
│   └── completion.yaml
├── completion/
│   ├── nusc_utils.py           # nuScenes 读取、状态转换、路径、CUDA 初始化
│   ├── build_targets.py        # temporary / terminal gap 构建与路由
│   ├── run_experts.py          # CTRA / QCStyle / LAFormer 路由执行
│   ├── merge_annotations.py    # 合并 annotation / prev-next / instance
│   ├── export_dataset.py       # 导出完整 metadata
│   ├── validate_dataset.py     # 最终 JSON 校验与统计
│   ├── visualize_completion.py # 6 相机 + BEV 可视化
│   └── eval_holdout.py         # 留出重建精度验证
├── experts/
│   ├── ctra/                   # CTRA + Hermite + 车道投影（README.md）
│   ├── qcs_style/              # QCStyle 训练、推理、评测（README.md）
│   └── laformer/               # LAFormer 终端外推专家（README.md）
├── scripts/
│   ├── 10_build_targets.sh
│   ├── 11_vectorize_targets.sh
│   ├── 12_run_experts.sh
│   ├── 13_merge_annotations.sh
│   ├── 14_validate.sh
│   ├── 15_visualize.sh
│   └── 16_eval_holdout.sh
└── outputs/
```

`experts/qcs_style` 只负责 pseudo-gap 训练、推理和评测；`completion` 负责真实数据补全、合并和校验。

---

## 3. 数据流

```text
nuScenes v1.0-trainval
  │
  ├── GT annotations
  ├── sample / instance / category / visibility
  ├── ego_pose / sample_data
  └── maps（lane / lane_connector）
        │
        ▼
① 构建补全目标：temporary gap + terminal gap
        ▼
② 目标地图向量化
        ▼
③ 专家路由
   ├── 短/直行 temporary → CTRA + 车道投影
   ├── 长/转弯/路口 temporary → QCStyle
   ├── QCStyle 失败/低置信 → CTRA
   ├── terminal → LAFormer 外推（固定 6 帧）
   └── zero-point → 不补
        ▼
④ 补全框 + provenance / confidence
        ▼
⑤ 合并 sample_annotation + prev/next + instance
        ▼
⑥ 校验 + 统计 + sidecar
```

---

## 4. 缺口定义

| 类型 | 定义 | 处理 |
|---|---|---|
| observable | 有 annotation，且点数 > 0 | 保留 |
| zero-point | 有 annotation，但点数为 0 | 保留，不新增补全框 |
| temporary gap | 同一 instance 相邻两条 annotation 之间缺失至少 1 帧 | 按路由补全 |
| terminal gap | 最后一条 annotation 之后固定 6 帧；scene 剩余不足 6 帧则到 scene 结束 | 外推 |

不补：

- 物体第一次出现之前的帧；
- 整个 scene 都没有 annotation 的实例；
- 超出地图/传感器范围、物理不可能的轨迹。

---

## 5. 专家路由

| 场景 | 专家 | 输出 | 当前状态 |
|---|---|---|---|
| zero-point | 不补 | 原框 | 已实现 |
| 短/直行 temporary gap | CTRA Hermite + 车道投影 | `x,y,yaw` | 已实现 |
| 长/转弯/路口 temporary gap | QCStyle | `x,y,yaw,confidence` | 已实现 |
| QCStyle 失败/低置信 | CTRA | `x,y,yaw` | 已实现 |
| terminal gap | LAFormer | `x,y,yaw` | 已实现终端专家；checkpoint 缺失时可配置 CTRA fallback |
| 所有场景回退 | CTRA | `x,y,yaw` | 已实现（QCStyle 低置信帧 / LAFormer checkpoint 缺失） |

路由规则：

```text
terminal                                      -> laformer
num_missing > max_qcs_missing                 -> ctra
len(history) < 2 or len(future) < 2           -> ctra
duration <= short_duration
  and heading_change <= straight_heading      -> ctra
otherwise                                     -> qcs
```

QCStyle 输出某帧 `confidence < qcs_confidence` 或该帧缺失时，该帧回退 CTRA。

---

## 6. QCStyle-Best 选型

| 模块 | 选型 |
|---|---|
| Encoder | lane-level map encoder + agent-level neighbor encoder + relative geometry attention |
| Map | lane + lane_connector polyline → lane token，lane-lane 相对几何 attention |
| Agents | history + future endpoints + per-agent temporal encoding + agent-agent relative attention |
| Decoder | query-centric relative geometry + masked gap queries |
| Geometry | endpoint residual |
| Loss | L2 + endpoint + map（车辆、GT 近车道门控）+ velocity/accel + collision + confidence |
| Uncertainty | confidence head + CTRA fallback |
| Class | 8 类统一 class embedding |

当前验证集指标（pseudo-gap，11.8M 模型）：

- L2 mean `0.1548m`，final `0.0789m`
- yaw `0.0379 rad`
- BEV IoU `0.8006`
- boundary L2 `0.0620 / 0.0627m`

中心精度最好；yaw/boundary 不是该模型强项，boundary 敏感场景可回退旧 gated checkpoint。

---

## 7. LAFormer 终端专家

定位：只处理 terminal gap，输入最后 5 帧 history，输出最后一条 annotation 之后固定 6 帧。

| 模块 | 选型 |
|---|---|
| 输入 | 5 帧 history：局部 `x, y, cos, sin, vx, vy, dt` |
| 几何编码 | Fourier 位置编码 + heading 编码 + 时间编码 + class embedding |
| Encoder | 轻量 Transformer encoder（history tokens） |
| Decoder | 6 个未来时间 query + Transformer decoder |
| 输出 | 每帧 `x, y, cos, sin` + confidence |
| Baseline | constant-velocity + yaw rate 外推，网络学习残差 |
| Loss | masked L2 + cos + confidence 校准 |
| 训练数据 | GT 轨迹构造 5→6 pseudo-terminal，future 必须连续 |
| Checkpoint | `experts/laformer/outputs/best.pt` |

文件：

```text
experts/laformer/
├── build_terminal_data.py   # 构建 pseudo-terminal 训练数据
├── dataset.py               # history padding + query 时间
├── model.py                 # LAFormerLite
├── train.py                 # 训练与验证
├── expert.py                # 推理接口 + CTRA fallback
└── configs/laformer.yaml
```

缺失 checkpoint 时，只有 `laformer_allow_ctra_fallback: true` 才回退 CTRA，并标记 `expert = "ctra-fallback"`。

---

## 8. Annotation 合并规则

### 8.1 补全目标字段

```json
{
  "token": "新32位hex",
  "sample_token": "缺失帧sample_token",
  "instance_token": "继承原instance_token",
  "visibility_token": "1",
  "attribute_tokens": [],
  "translation": [x, y, z],
  "size": [w, l, h],
  "rotation": [qw, qx, qy, qz],
  "prev": "前一条annotation token",
  "next": "后一条annotation token",
  "num_lidar_pts": 0,
  "num_radar_pts": 0,
  "provenance": "interpolated | learned | extrapolated",
  "confidence": 0.0,
  "is_occluded": 1
}
```

- 只有补全目标加 `provenance` / `confidence` / `is_occluded`；
- 原始 annotation 完全不动；
- 原始 zero-point 框保留原 `visibility_token`，不额外加 `is_occluded`；
- `attribute_tokens` 统一空列表；
- `velocity` 不进 annotation JSON，放 sidecar。

### 8.2 prev / next

脚本输出两版：

- `completed/sample_annotation.json`：重建完整链，原始 annotation 的 `prev/next` 也经过补全框；
- `preserved/sample_annotation.json`：原始 `prev/next` 保持不变，补全框自身写邻居，原始链不经过补全框。

### 8.3 instance

- `nbr_annotations = 原始数量 + 新增数量`（completed 与 preserved 相同）；
- `first_annotation_token` 不变；
- `completed/instance.json`：`last_annotation_token` = 合并链尾（可能是补全框）；
- `preserved/instance.json`：`last_annotation_token` 保持原始最后一条，因为 preserved 的链不经过补全框；
- `completed/sample.json`、`preserved/sample.json` 直接复制原始 sample 表；devkit 加载时会从 `sample_annotation.json` 重建 `sample['anns']`，不需要写该字段。

### 8.4 输出

```text
outputs/v1.0-trainval-permanence/
├── completed/
│   ├── sample_annotation.json
│   ├── instance.json
│   └── sample.json
├── preserved/
│   ├── sample_annotation.json
│   ├── instance.json
│   └── sample.json
├── sidecar/
│   ├── completed_boxes_sidecar.jsonl
│   └── completed_boxes_sidecar.csv
└── reports/
    ├── merge_report.json
    └── validation_report.json
```

三张表按官方格式写出（`indent=0`，一行一个字段），文件大小可直接与原始表对比。

完整数据集元数据（`--full`）：

```text
outputs/dataset/v1.0-trainval-completed/
outputs/dataset/v1.0-trainval-preserved/
```

可视化：

```text
outputs/visualizations/<scene>/<frame:04d>_<sample>_overview.png
outputs/visualizations/<scene>/<frame:04d>_<sample>_cameras.png
outputs/visualizations/<scene>/<frame:04d>_<sample>_bev.png
```

`<frame:04d>` 为该帧在 scene 内的绝对帧号（1 起、补零到 4 位），与 `--gap-type` 等过滤无关，按文件名排序即时间顺序。

留出重建验证：

```text
outputs/holdout/holdout_report.json
outputs/holdout/holdout_report.csv
```

Sidecar 字段：

```text
scene_token, sample_token, instance_token, class_name,
translation, size, rotation, velocity_global,
provenance, expert, confidence, is_occluded,
attribute_tokens_inferred, gap_type, gap_start, gap_end
```

---

## 9. 补全结果与精度

### 9.1 数据集补全构成

| 项目 | 数量 | 占比 |
|---|---|---|
| 原始标注 | 985739 | — |
| zero-point | 180,448 | - |
| **新增补全框** | **92,590** | **100%** |
| ├ 外推（LAFormer，终点缺口） | 89,325 | 96.5% |
| ├ 插值（CTRA，中段缺口） | 2,662 | 2.9% |
| └ 学习（QCStyle，中段缺口） | 603 | 0.7% |
| 补全后总标注 | 1,258,777 | 原标注 + 27.7% |

终点缺口占新增的 96.5%，是因为 nuScenes 里有 16,884 个目标在 scene 结束前消失，每个补 6 帧（场景剩余不足则截断）；中段缺口总量小（3,265 个框），其中只有 603 个框落在 QCStyle 路由上（缺口较长或转弯/路口）。

### 9.2 重建精度

协议：在 val 可见轨迹上挖段（1,000 个中段 + 1,000 个终点 target）、用同一套补全流程重建、与原始真值比较，按来源/类别/时长/运动分层，并按 9.1 的真实补全分布加权。

| Label Subset | Labels | L2 err. (m) ↓ µ / P90 | BEV IoU ↑ µ / P10 | Hit Rate ↑ <2m / <1m |
|---|---|---|---|---|
| All | 1.00 | 0.141 / 0.349 | 0.847 / 0.579 | 0.995 / 0.982 |
| zero-point | 0.66 | – | – | – |
| extrapolated | 0.33 | 0.196 / 0.501 | 0.812 / 0.446 | 0.987 / 0.961 |
| interpolated | 0.01 | 0.105 / 0.280 | 0.870 / 0.667 | 1.000 / 0.995 |
| vehicle | 0.72 | 0.156 / 0.394 | 0.886 / 0.695 | 0.994 / 0.978 |
| pedestrian | 0.25 | 0.092 / 0.222 | 0.778 / 0.451 | 1.000 / 0.997 |
| two-wheeler | 0.03 | 0.304 / 0.784 | 0.695 / 0.126 | 0.975 / 0.930 |
| 0–2 s | 0.215 | 0.106 / 0.272 | 0.874 / 0.648 | 0.997 / 0.989 |
| 2–4 s | 0.782 | 0.164 / 0.388 | 0.836 / 0.553 | 0.991 / 0.974 |
| 4–6 s | 0.02 | 0.127 / 0.320 | 0.841 / 0.578 | 1.000 / 0.995 |
| ≥6 s | 0.01 | 0.218 / 0.567 | 0.789 / 0.403 | 1.000 / 0.962 |
| stationary | 0.72 | 0.075 / 0.190 | 0.916 / 0.771 | 0.998 / 0.997 |
| straight | 0.24 | 0.243 / 0.547 | 0.748 / 0.398 | 0.988 / 0.957 |
| turning | 0.04 | 0.258 / 0.647 | 0.695 / 0.331 | 0.993 / 0.965 |

说明：

- `L2 err.` 是补全框与真值框中心的平面距离，µ 为均值、P90 为 90 分位（90% 的帧不超过该值）；
- `BEV IoU` 是鸟瞰旋转框的交并比，µ 为均值、P10 为 10 分位（最差 10% 低于该值）；
- `Hit Rate` 是中心误差小于阈值的帧占比，括号内依次为 <2 m、<1 m；

对照 BeyondSight（Table 10，其加权生成行）：外推 `0.56 / 1.15 m`、插值 `0.24 / 0.60 m`、整体 `0.50 / 1.04 m`，BEV IoU `0.77 / 0.36`，Hit `0.95 / 0.92`。本方案中心误差低 2–3 倍，交并比与命中率更高。