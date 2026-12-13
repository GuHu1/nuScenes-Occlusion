# LAFormer

只负责 terminal gap：最后一条 annotation 之后固定 6 帧。  
环境安装和全流程命令见项目根 [INSTALL.md](../../INSTALL.md)。

## 输入输出

- 输入：最后 5 帧 history；
- 输出：6 帧未来框，scene 剩余不足 6 帧时按实际帧数输出；
- 每帧输出 `x, y, cos(yaw), sin(yaw)` + confidence。

## 模型

| 模块 | 说明 |
|---|---|
| 状态特征 | 局部 `x, y, cos, sin, vx, vy, dt` |
| 编码 | Fourier 位置 + heading + 时间 + class embedding |
| Encoder | 2 层 Transformer |
| Decoder | 3 层 Transformer，6 个未来时间 query |
| Baseline | constant-velocity + yaw rate 外推，网络学习残差 |

## 训练数据

```bash
python experts/laformer/build_terminal_data.py \
  --config configs/completion.yaml \
  --data-root "$DATA" \
  --out-dir "$LAFORMER_DATA"
```

- 5 帧 history，6 帧连续 future；
- stride 4；
- 输出 `laformer_terminal_train.json` / `laformer_terminal_val.json`。

## Loss

masked smooth L1 + cos + confidence 校准（目标 `exp(-L2)`）。

## 训练

```bash
cd "$PROJECT_ROOT"

python experts/laformer/train.py \
  --config experts/laformer/configs/laformer.yaml \
  --train "$LAFORMER_DATA/laformer_terminal_train.json" \
  --val "$LAFORMER_DATA/laformer_terminal_val.json" \
  --out-dir "$LAFORMER_ROOT/outputs" \
  --device cuda:0
```

Checkpoint：

```text
experts/laformer/outputs/best.pt
```

## 回退

`laformer_allow_ctra_fallback: true` 时，checkpoint 缺失回退 CTRA，标记 `expert = "ctra-fallback"`。

## 依赖

torch / numpy / pyyaml，均已包含在根 INSTALL 的 `qcs` 环境中。

## 限制

只用 history，不用地图和邻居；长时外推会漂移。
