# EviGuard v10 实验脚本说明

这些脚本用于把 v10 里分散的入口整理成可直接运行的组合。

## 结论
- `run_all.sh` 现在适合 **主实验单条链路**: 预计算 -> 训练 EviGuard -> 评估 EviGuard。
- 但它 **不覆盖** 你要的整套矩阵: baseline 全套、ablation 全套、抽样版、全量版。
- 而且 `run_all.sh` 每次都会 `precompute_evidence.py --rebuild --force`，反复跑整套实验时会重复重建缓存，比较浪费。
- 所以这里不强行改坏原来的 `run_all.sh`，而是新增一组更稳的 `.sh` 包装脚本。

## 推荐脚本

### 抽样版
- `10_main_sample.sh`：只跑 EviGuard 主实验的抽样评估
- `11_baselines_sample.sh`：跑全部 baseline 的抽样评估
- `12_ablations_sample.sh`：跑全部消融的抽样评估
- `13_suite_sample_all.sh`：一键串起来跑“主实验 + baseline + ablation”抽样版

### 全量版
- `20_main_full.sh`：只跑 EviGuard 主实验全量
- `21_baselines_full.sh`：跑全部 baseline 全量
- `22_ablations_full.sh`：跑全部消融全量
- `23_suite_full_all.sh`：一键串起来跑“主实验 + baseline + ablation”全量版

### 其他必要组合
- `30_eval_only_full.sh`：已有 checkpoint 时，只做全量评估，不重新训练
- `99_quick_smoke.sh`：快速烟雾测试，先确认环境、路径、API、数据没炸

## 环境变量覆盖
每个脚本都支持环境变量覆盖，例如：

```bash
CONFIG=configs/default.yaml MODEL=llava SEED=42 SAMPLE_N=200 bash experiment_sh/13_suite_sample_all.sh
```

常用变量：
- `CONFIG`，默认 `configs/default.yaml`
- `MODEL`，默认 `llava`
- `SEED`，默认 `42`
- `SAMPLE_N`，默认 `200`
- `SAMPLING`，默认 `stratified`
- `TAG_PREFIX`，默认 `llava`
- `PRECOMPUTE_MODE`，可选 `reuse` / `rebuild` / `skip`，默认 `reuse`

## PRECOMPUTE_MODE 建议
- 第一次跑：`PRECOMPUTE_MODE=rebuild`
- 后续重复跑：`PRECOMPUTE_MODE=reuse`
- 明确确认缓存已齐：`PRECOMPUTE_MODE=skip`
