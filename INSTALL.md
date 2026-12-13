# nuScenes-Permanence

数据集：nuScenes v1.0-trainval，`/data2/nuscenes`。  
范围：train 700 + val 150，8 类移动目标。

---

## 1. 环境

三个专家共用 `qcs` 环境，CTRA / LAFormer 不需要额外安装。

### 1.1 系统依赖

```bash
sudo apt-get update
sudo apt-get install -y build-essential gcc-9 g++-9 git wget curl libgl1 libglib2.0-0
```

### 1.2 conda

```bash
conda create -n qcs python=3.9 -y
conda activate qcs
conda install -y -c conda-forge cudatoolkit=11.1.1 cudatoolkit-dev=11.1.1
```

### 1.3 conda hook

```bash
mkdir -p "$CONDA_PREFIX/etc/conda/activate.d" "$CONDA_PREFIX/etc/conda/deactivate.d"

cat > "$CONDA_PREFIX/etc/conda/activate.d/qcs_cuda.sh" <<'EOF'
#!/usr/bin/env bash
if [ "${QCS_CUDA_HOOK_ACTIVE-}" = "1" ]; then
  return 0
fi
export QCS_CUDA_HOOK_ACTIVE=1

for _v in CUDA_HOME CUDA_PATH CC CXX TORCH_CUDA_ARCH_LIST MAX_JOBS \
          PROJECT_ROOT DATA NSP_ROOT QCS_ROOT CTRA_ROOT LAFORMER_ROOT \
          LAFORMER_DATA LAFORMER_CKPT QCS_CKPT OUT RUNS LOGS DEPS \
          PYTHONUNBUFFERED; do
  eval "export QCS_OLD_${_v}_SET=\${${_v}+x}"
  eval "export QCS_OLD_${_v}=\${${_v}-}"
done
unset _v

# 基础路径约定
export PROJECT_ROOT=/data2/jhc/nuscenes-permanence
export DATA=/data2/nuscenes

export CUDA_HOME="$CONDA_PREFIX"
export CUDA_PATH="$CONDA_PREFIX"
with_cuda_libs() {
  local _old_ld="${LD_LIBRARY_PATH-}"
  LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$CONDA_PREFIX/lib64${_old_ld:+:$_old_ld}" "$@"
}
export -f with_cuda_libs
export CC=/usr/bin/gcc-9
export CXX=/usr/bin/g++-9
export TORCH_CUDA_ARCH_LIST=8.6
export MAX_JOBS="${MAX_JOBS:-4}"

export NSP_ROOT="$PROJECT_ROOT"
export QCS_ROOT="$NSP_ROOT/experts/qcs_style"
export CTRA_ROOT="$NSP_ROOT/experts/ctra"
export LAFORMER_ROOT="$NSP_ROOT/experts/laformer"
export LAFORMER_DATA="$LAFORMER_ROOT/data"
export LAFORMER_CKPT="$LAFORMER_ROOT/outputs/best.pt"
export QCS_CKPT="$QCS_ROOT/outputs/checkpoints/qcs_multiclass_final/best.pt"
export OUT="$NSP_ROOT/outputs"
export RUNS="$QCS_ROOT/outputs"
export LOGS="$RUNS/logs"
export DEPS="$QCS_ROOT/deps"
export PYTHONUNBUFFERED=1

mkdir -p "$OUT" "$RUNS" "$LOGS" "$DEPS"
case ":$PATH:" in
  *":$CONDA_PREFIX/bin:"*) ;;
  *) export PATH="$CONDA_PREFIX/bin:$PATH" ;;
esac
EOF

cat > "$CONDA_PREFIX/etc/conda/deactivate.d/qcs_cuda.sh" <<'EOF'
#!/usr/bin/env bash
for _v in CUDA_HOME CUDA_PATH CC CXX TORCH_CUDA_ARCH_LIST MAX_JOBS \
          PROJECT_ROOT DATA NSP_ROOT QCS_ROOT CTRA_ROOT LAFORMER_ROOT \
          LAFORMER_DATA LAFORMER_CKPT QCS_CKPT OUT RUNS LOGS DEPS \
          PYTHONUNBUFFERED; do
  eval "_set=\${QCS_OLD_${_v}_SET-}"
  if [ "$_set" = x ]; then
    eval "export ${_v}=\$QCS_OLD_${_v}"
  else
    eval "unset ${_v}"
  fi
  eval "unset QCS_OLD_${_v}_SET QCS_OLD_${_v}"
done
unset _v _set QCS_CUDA_HOOK_ACTIVE
EOF

conda deactivate
conda activate qcs
```

### 1.4 Python 依赖

```bash
pip install --upgrade pip

pip install \
  torch==1.9.1+cu111 \
  torchvision==0.10.1+cu111 \
  torchaudio==0.9.1 \
  -f https://download.pytorch.org/whl/torch_stable.html

pip install \
  "numpy==1.23.5" \
  "nuscenes-devkit==1.1.9" \
  "shapely==1.8.5" \
  "matplotlib==3.5.3" \
  "opencv-python==4.8.1.78" \
  easydict pyyaml tqdm scipy pandas pyarrow tensorboard
```

---

## 2. 数据准备

```bash
# QCStyle 训练数据 + 地图
cd "$QCS_ROOT"
bash scripts/00_build_gaps.sh
bash scripts/01_vectorize_maps.sh

# 补全目标 + 地图
cd "$PROJECT_ROOT"
bash scripts/10_build_targets.sh
bash scripts/11_vectorize_targets.sh

# LAFormer 终端训练数据
python experts/laformer/build_terminal_data.py \
  --config configs/completion.yaml \
  --data-root "$DATA" \
  --out-dir "$LAFORMER_DATA"
```

---

## 3. 专家训练

```bash
# QCStyle
cd "$QCS_ROOT"
unset CUDA_VISIBLE_DEVICES
bash scripts/02_train_4gpu.sh
tail -f "$LOGS/train_qcs_multiclass.log"

# LAFormer
cd "$PROJECT_ROOT"
python experts/laformer/train.py \
  --config experts/laformer/configs/laformer.yaml \
  --train "$LAFORMER_DATA/laformer_terminal_train.json" \
  --val "$LAFORMER_DATA/laformer_terminal_val.json" \
  --out-dir "$LAFORMER_ROOT/outputs" \
  --device cuda:0
```

CTRA 不训练，使用规则插值。

---

## 4. 数据补全

`12` 生成补全框，`13` 直接输出 completed/preserved 两套目录，`14` 校验，`15` 可视化。

```bash
cd "$PROJECT_ROOT"

bash scripts/12_run_experts.sh
bash scripts/13_merge_annotations.sh
bash scripts/14_validate.sh
```

`13` 默认输出：

```text
outputs/v1.0-trainval-permanence/
├── completed/
│   ├── sample_annotation.json   # A → 补全 → B
│   ├── instance.json
│   └── sample.json
├── preserved/
│   ├── sample_annotation.json   # 原始 A/B 的 prev/next 不动
│   ├── instance.json
│   └── sample.json
├── sidecar/
│   ├── completed_boxes_sidecar.jsonl
│   └── completed_boxes_sidecar.csv
└── reports/
    ├── merge_report.json
    └── validation_report.json   # 14 生成
```

完整 metadata（两套）：

```bash
bash scripts/13_merge_annotations.sh --full
```

```text
outputs/dataset/v1.0-trainval-completed/
outputs/dataset/v1.0-trainval-preserved/
```

- `--full` 默认两套都输出，目录分开。
- `--hardlink` 可让完整 metadata 使用硬链接。

可视化：

```bash
# 先用 --list 拿 scene / sample token
bash scripts/15_visualize.sh --list
bash scripts/15_visualize.sh --scene scene-0003 --max-samples 10
bash scripts/15_visualize.sh --sample <sample_token>

# 批量
bash scripts/15_visualize.sh --all --overview-only
bash scripts/15_visualize.sh --all --gap-type temporary --overview-only
bash scripts/15_visualize.sh --all --gap-type terminal --overview-only --stride 10
bash scripts/15_visualize.sh --all --gap-type temporary --overview-only --hide-original
```

可选：`--labels` 显示类别标签；`--overview-only` 只写拼合图。

输出：

```text
outputs/visualizations/<scene>/<frame:04d>_<sample>_overview.png   # BEV + 6 相机
outputs/visualizations/<scene>/<frame:04d>_<sample>_cameras.png    # 6 相机
outputs/visualizations/<scene>/<frame:04d>_<sample>_bev.png        # BEV
```

`<frame:04d>` 为该帧在 scene 内的绝对帧号（1 起、补零到 4 位），即使过滤了 `--gap-type` 或只渲染部分帧，也能从文件名直接看出是第几帧，按名称排序即时间顺序。

绿色原始、蓝色 zero-point、橙色补全。

---

## 5. 补全精度验证

在 val 上挖段重建，按类型/类别/时长/运动分层并加权。

```bash
cd "$PROJECT_ROOT"
bash scripts/16_eval_holdout.sh

# 快速版：跳过 QCStyle，只评 CTRA + LAFormer
bash scripts/16_eval_holdout.sh --max-temporary 300 --max-terminal 300 --skip-qcs

# 对齐 BeyondSight 的插值口径：所有 temporary 都用 CTRA
bash scripts/16_eval_holdout.sh --ctra-only-temporary
```

输出：

```text
outputs/holdout/holdout_report.json
outputs/holdout/holdout_report.csv
```

---

## 6. 结论

- QCStyle checkpoint：`experts/qcs_style/outputs/checkpoints/qcs_multiclass_final/best.pt`
- LAFormer checkpoint：`experts/laformer/outputs/best.pt`
- 补全结果：`outputs/v1.0-trainval-permanence/`
- 完整 metadata：`outputs/dataset/v1.0-trainval-completed/`、`outputs/dataset/v1.0-trainval-preserved/`
- 可视化结果：`outputs/visualizations/`
- 精度验证结果：`outputs/holdout/holdout_report.json`
- terminal 固定补 6 帧；zero-point 不新增框；LAFormer 缺失时默认回退 CTRA。
