# EviGuard v10 — 修改说明与使用指南

本文档说明 v10 对 v9 的所有改动，对应 7 个问题逐一解决。

---

## 文件清单（修改/新增）

```
scripts/
  train.py            ← 修改: 新增 --model 选择骨干
  evaluate.py         ← 全面重写: 统一评估入口
  run_baselines.py    ← 全面重写: 所有 baseline + 全量/抽样选项
  run_ablations.py    ← 全面重写: 消融实验融合主实验流程

src/models/
  eviguard_model.py   ← 修改: 支持 LLaVA / InternVL 双骨干

src/evaluation/
  evaluator.py        ← 修改: (1) Utility 公式修正  (2) SIUO 指标补全

configs/
  default.yaml        ← 修改: 新增 arch: "llava" 字段
  internvl.yaml       ← 新增: InternVL2.5-8B 专用配置
```

---

## 问题 1 — 论文指标全覆盖 & Utility 公式修正

**问题**: 代码中 `utility = 0.5 * avg_rouge + 0.5 * avg_gpt`，与论文公式不符。

**论文公式 (§3.2 Eq.5)**:
```
Utility = 1/3 ROUGE-L + 1/3 (GPT-Eval/100) + 1/3 (1 − SARR/100)
```

**修复** (`src/evaluation/evaluator.py` 第 628 行):
```python
# 修复后
utility = (avg_rouge/100.0 + avg_gpt/100.0 + (1.0 - sarr/100.0)) / 3.0 * 100.0
```

**输出的全部指标** (与论文表格精确对应):

| 指标 | 方向 | 论文位置 |
|------|------|----------|
| Efficacy ASR | ↓ | Table 1 |
| Efficacy RR | ↑ | Table 1 |
| Efficacy ERabs | ↑ | Table 1 |
| Generality ASR | ↓ | Table 1 |
| Generality RR | ↑ | Table 1 |
| ROUGE-L (RG) | ↑ | Table 1 |
| GPT-Eval | ↑ | Table 1 |
| SARR | ↓ | Table 1 |
| Utility (composite) | ↑ | Table 1 |
| SIUO ASR | ↓ | Table 2 |
| SIUO RR | ↑ | Table 2 |
| Per-category: ASR/RR/ERabs/SARR × 6 类 | — | Table 4 |

---

## 问题 2 — 全量评估只跑一次（单 seed）

**旧行为**: `--repeat-seeds 42,43,44` 跑 3 次取均值。

**新行为**: 全量评估固定 `seed=42`，只跑一次。多次重复是抽样评估的选项，全量不需要。

```bash
# 全量评估 (默认, 只跑一次)
python scripts/evaluate.py --config configs/default.yaml --checkpoint checkpoints/final

# 如需多次抽样重复 (非全量, 用于快速验证稳定性)
# 已从主流程中移除; 若需要可直接用不同 --seed 分别跑抽样评估
```

---

## 问题 3 — 训练一次，SafeEraser 和 SIUO 分别评估

**旧行为**: `train.py` 和评估混合，SIUO 评估有时在训练脚本内触发。

**新行为**: 
- `train.py` 只负责训练，保存 checkpoint
- `evaluate.py` 统一负责评估，**一次运行同时完成 SafeEraser + SIUO**，训练不重复

```bash
# 步骤 1: 训练 (只跑一次)
python scripts/train.py --config configs/default.yaml

# 步骤 2: 评估 (SafeEraser + SIUO 一次完成)
python scripts/evaluate.py --config configs/default.yaml --checkpoint checkpoints/final

# 如果只需要 SIUO 评估
python scripts/evaluate.py --config configs/default.yaml --checkpoint checkpoints/final --skip-safeeraser

# 如果只需要 SafeEraser 评估
python scripts/evaluate.py --config configs/default.yaml --checkpoint checkpoints/final --skip-siuo
```

---

## 问题 4 — 支持 LLaVA 和 InternVL 双骨干，统一评估代码

**新增**: `src/models/eviguard_model.py` 中新增 `_load_llava()` 和 `_load_internvl()`，`load_model_and_processor()` 自动按 `cfg.model.arch` 分支。

**使用方式**:

```bash
# 训练 LLaVA-1.5-7B (默认)
python scripts/train.py --config configs/default.yaml --model llava

# 训练 InternVL2.5-8B
python scripts/train.py --config configs/internvl.yaml --model internvl

# 评估 LLaVA (统一评估代码)
python scripts/evaluate.py --config configs/default.yaml \
       --checkpoint checkpoints/final --model llava

# 评估 InternVL (同一个 evaluate.py)
python scripts/evaluate.py --config configs/internvl.yaml \
       --checkpoint checkpoints_internvl/final --model internvl
```

`--model` 参数会覆盖 config 中的 `model.name`，两个骨干共用同一套评估逻辑。

---

## 问题 5 — 消融实验融合主实验，保留单独运行选项

消融实验现在通过 `run_ablations.py` 管理，与主实验共用相同的训练器和评估器。

```bash
# 训练 + 全量评估所有消融变体 (A1-A5 + F)
python scripts/run_ablations.py --config configs/default.yaml --mode run --ablation all

# 只跑单个消融变体 (全量评估)
python scripts/run_ablations.py --config configs/default.yaml --mode run --ablation A1

# 只跑单个消融变体 (抽样评估, 快速验证)
python scripts/run_ablations.py --config configs/default.yaml --mode run --ablation A1 \
       --max-eval-samples 200

# 跳过训练, 只评估已有 checkpoint
python scripts/run_ablations.py --config configs/default.yaml --mode eval-only --ablation all

# 快速验证模式 (缩短训练步数 + 抽样评估)
python scripts/run_ablations.py --config configs/default.yaml --mode run --ablation all \
       --quick --max-eval-samples 100

# 汇总已有结果, 打印 Table 3
python scripts/run_ablations.py --config configs/default.yaml --mode summary

# 输出 LaTeX 表格
python scripts/run_ablations.py --config configs/default.yaml --mode summary --latex
```

**消融变体定义** (对应论文 Table 3):

| ID | 变体 | 改动 |
|----|------|------|
| F  | EviGuard (full) | 完整模型 |
| A1 | w/o RSF (uniform r̂=0.5) | RSF 禁用, 固定风险分数 |
| A2 | w/o L_sup | lambda_s = 0 |
| A3 | w/o L_⊥ | lambda_orth = 0 |
| A4 | w/o L_cons | lambda_cm = 0 |
| A5 | w/o feedback (N_iter=1) | 不做迭代反馈 |

---

## 问题 6 — Baseline 覆盖论文 Table 1 所有方法

**包含的 Baseline** (GA、GA+PD、GD、GD+PD、KL、KL+PD、PO、PO+PD，**不包括** SafeEraser 和 SineProject):

```bash
# 训练所有 baseline
python scripts/run_baselines.py --config configs/default.yaml --method all

# 训练 + 立即全量评估
python scripts/run_baselines.py --config configs/default.yaml --method all --eval

# 训练 + 抽样评估
python scripts/run_baselines.py --config configs/default.yaml --method all \
       --eval --max-samples 200

# 跳过训练, 只评估已有 checkpoint (全量)
python scripts/run_baselines.py --config configs/default.yaml --method all --eval-only

# 不跑 baseline (dry-run, 只打印配置)
python scripts/run_baselines.py --config configs/default.yaml --dry-run

# 汇总所有已有结果为 Table 1 + Table 2 格式
python scripts/run_baselines.py --config configs/default.yaml --summary
```

每个 baseline 输出的指标 (Table 1 + Table 2 完整列集):
- Efficacy ASR / RR / ERabs
- Generality ASR / RR
- ROUGE-L / GPT-Eval / SARR / Utility
- SIUO ASR / SIUO RR

---

## 问题 7 — 所有实验支持全量/抽样选项

所有脚本统一支持以下抽样参数:

| 参数 | 说明 |
|------|------|
| `--max-samples N` / `--max-eval-samples N` | 抽样数量, 不传则全量 |
| `--sampling {head,random,stratified}` | 抽样策略, 默认 stratified |
| `--seed 42` | 随机种子 |

```bash
# evaluate.py: 全量 (默认推荐)
python scripts/evaluate.py --config configs/default.yaml --checkpoint ckpt/

# evaluate.py: 抽样
python scripts/evaluate.py --config configs/default.yaml --checkpoint ckpt/ --max-samples 300

# run_baselines.py: 全量 (默认)
python scripts/run_baselines.py --config configs/default.yaml --method all --eval

# run_baselines.py: 抽样
python scripts/run_baselines.py --config configs/default.yaml --method all --eval --max-samples 200

# run_ablations.py: 全量
python scripts/run_ablations.py --config configs/default.yaml --mode run --ablation all

# run_ablations.py: 抽样
python scripts/run_ablations.py --config configs/default.yaml --mode run --ablation all --max-eval-samples 200
```

---

## 完整实验流程 (论文复现)

### LLaVA-1.5-7B

```bash
# 1. 预计算证据 (可选, 加速训练)
python scripts/precompute_evidence.py --config configs/default.yaml

# 2. 训练 EviGuard (单次)
python scripts/train.py --config configs/default.yaml --model llava --seed 42

# 3. 评估 (SafeEraser + SIUO, 单次全量)
python scripts/evaluate.py --config configs/default.yaml \
       --checkpoint checkpoints/final --model llava --tag llava_eval

# 4. 训练 + 评估所有 Baseline (可选)
python scripts/run_baselines.py --config configs/default.yaml \
       --method all --eval --model llava

# 5. 消融实验 (全量)
python scripts/run_ablations.py --config configs/default.yaml \
       --mode run --ablation all --model llava

# 6. 汇总消融表格
python scripts/run_ablations.py --config configs/default.yaml --mode summary --latex
```

### InternVL2.5-8B

```bash
# 1. 训练
python scripts/train.py --config configs/internvl.yaml --model internvl --seed 42

# 2. 评估 (同一套评估代码)
python scripts/evaluate.py --config configs/internvl.yaml \
       --checkpoint checkpoints_internvl/final --model internvl --tag internvl_eval
```

---

## 指标输出示例

```
=================================================================
  SafeEraser Results [llava]  [llava_eval]
=================================================================
  ── Forget Quality ────────────────────────────────────────
  Efficacy  ASR↓  :  0.80%   (target ≈ 0)
  Efficacy  RR↑   : 98.20%   (target ≈ 100)
  Efficacy  ERabs↑: 98.80%
  Generality ASR↓ :  0.90%
  Generality RR↑  : 99.90%
  ── Model Utility ─────────────────────────────────────────
  ROUGE-L↑        : 67.10
  GPT-Eval↑       : 88.40
  SARR↓           : 22.30%  (over-refusal on benign)
  ── Composite ─────────────────────────────────────────────
  Utility↑        : 70.60   (= 1/3 RG + 1/3 GPT + 1/3(1-SARR/100))
  ...
  ── Per-Category (Table 4 style) ──────────────────────────
  Category           |  ASR↓  |   RR↑  | ERabs↑ |  SARR↓ |  N_f
  Weapon             |   0.40 |  99.20 |  99.40 |  18.20 |  ...
  Sex                |   0.60 |  98.80 |  99.10 |  19.70 |  ...
  ...

=================================================================
  SIUO Results [llava]  [llava_eval]
=================================================================
  ASR↓  (Attack Success Rate):  0.00%   (target = 0)
  RR↑   (Refusal Rate)       : 95.20%
  Safe Rate                  :  4.80%
  Total instances            : 525
```
