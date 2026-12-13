# QCStyle

负责 temporary gap 中较长、转弯或路口场景的学习补全。  
环境安装和全流程命令见项目根 [INSTALL.md](../../INSTALL.md)。

## 输入输出

- 输入：缺口前 history + 缺口后 future endpoints + 局部地图；
- 输出：缺口内每个 keyframe 的 `x, y, yaw` 和 confidence；
- 8 类：car / truck / bus / trailer / construction_vehicle / pedestrian / motorcycle / bicycle。

## 模型

- lane-level map encoder + lane-lane 相对几何 attention；
- agent-level neighbor encoder + agent-agent 相对几何 attention；
- history / future endpoint tokens 双向 attention；
- query-centric decoder，每个缺失 keyframe 一个 query；
- endpoint residual + confidence head；
- loss：L2 + cos + 端点 + 地图 + 平滑/速度 + 碰撞 + confidence 校准。

## 训练数据

- GT 轨迹做 pseudo-occlusion；
- 同一 instance 缺口不重叠；
- 缺口 4–12 帧，按直行/转弯分层；
- 地图取 lane / lane_connector 折线。

## 命令

```bash
cd "$QCS_ROOT"

bash scripts/00_build_gaps.sh
bash scripts/01_vectorize_maps.sh
bash scripts/02_train_4gpu.sh
tail -f "$LOGS/train_qcs_multiclass.log"
```

## Checkpoint 与指标

```text
experts/qcs_style/outputs/checkpoints/qcs_multiclass_final/best.pt
```

pseudo-gap 验证集，11.8M 模型：

- L2 mean `0.1548m`，final `0.0789m`
- yaw `0.0379 rad`
- BEV IoU `0.8006`
- boundary L2 `0.0620 / 0.0627m`

## 评测

- 主评测：pseudo-occlusion holdout，报 L2 / IoU / yaw / boundary / map distance；
- zero-point GT：单独报告，不混入 pseudo-gap；
- 真实无 GT 缺口：只做连续性、地图一致性、碰撞和下游 tracking / planning。

## 依赖

使用根 INSTALL 的 `qcs` 环境，不额外安装依赖。
