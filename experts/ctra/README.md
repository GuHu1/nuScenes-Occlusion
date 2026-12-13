# CTRA

规则型补全专家：负责 temporary gap 中短距离、近似直行的场景，以及 QCStyle 低置信帧的回退。  
环境安装和全流程命令见项目根 [INSTALL.md](../../INSTALL.md)。

## 方法

- 左右锚点位置、航向、速度做三次 Hermite 插值；
- z 线性插值；
- 车辆目标按 `map_polylines` 做最近车道投影；
- terminal 不归 CTRA，只有 LAFormer checkpoint 缺失时才兜底外推。

## 配置

```yaml
ctra:
  lane_projection_weight: 0.2
  lane_projection_radius: 2.5
  conf_interpolated: 0.60
  conf_extrapolated: 0.40
```

## 输出标记

| 场景 | provenance | expert | confidence |
|---|---|---|---|
| temporary 插值 | `interpolated` | `ctra` | `conf_interpolated` |
| terminal 兜底 | `extrapolated` | `ctra-fallback` | `conf_extrapolated` |

## 调用

由 `completion/run_experts.py` 调度，没有独立 CLI。

```python
from experts.ctra import CTRAExpert

frames = CTRAExpert().predict(target, cfg)
```

## 依赖

不需要训练、checkpoint 或额外安装；共用根 INSTALL 的 `qcs` 环境。

## 限制

- 长 gap 和强转弯误差会累积，这类 temporary gap 路由给 QCStyle；
- 车道投影只修正横向位置，不改变航向；
- 无地图时退化为纯 Hermite。
