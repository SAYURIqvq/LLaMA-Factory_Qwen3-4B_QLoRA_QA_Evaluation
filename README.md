# 中文医疗领域LLM微调

基于LLaMA-Factory框架对Qwen3-4B模型进行监督微调(SFT)，专注于中文医疗健康领域的问答任务。

## 项目概述

本项目使用QLoRA方法对Qwen3-4B模型进行高效微调，训练数据为Huatuo26M-Lite中文医疗问答数据集。

**技术栈**：
- **基础模型**: Qwen/Qwen3-4B
- **微调框架**: LLaMA-Factory v0.9.4
- **微调方法**: QLoRA (4-bit量化 + LoRA)
- **训练数据**: Huatuo26M-Lite（样本数可配置，见配置文件）
- **评估方法**: ChatGPT-based evaluation (20个测试问题)

## 快速开始

```bash
# 1. 安装依赖
cd LLaMA-Factory
pip install -e ".[torch,metrics]"

# 2. 下载并准备数据
python main.py download

# 3. 开始训练
python main.py train

# 4. 评估模型
python main.py evaluate

# 5. 推理测试
python main.py inference
```

详细步骤请参考 [QUICKSTART.md](QUICKSTART.md)

### 轻量验证（无需模型权重）

```bash
python validate_config.py
pip install -r requirements-dev.txt
python -m pytest tests -q
```

该验证会检查 LLaMA-Factory 训练 YAML、LoRA/QLoRA 参数范围和 `dataset_info.json` 的字段映射，避免配置错误到训练阶段才暴露。

## 项目结构

```
medical-llm-finetuning/
├── README.md                          # 项目文档（本文件）
├── QUICKSTART.md                      # 快速开始指南
├── requirements.txt                   # Python依赖
├── requirements-dev.txt               # 轻量测试依赖
├── validate_config.py                 # 训练配置和数据集元信息校验
├── main.py                            # 主程序统一入口
│
├── configs/
│   └── qwen_4b_optimized.yaml        # 4B模型优化配置
│
├── data/
│   ├── dataset_info.json             # 数据集配置
│   ├── train/
│   │   └── med_sft/                  # 训练数据集
│   │       ├── huatuo26m-lite.jsonl  # 医疗问答数据
│   │       └── dataset_info.json     # 数据集元信息
│   └── eval/
│       └── zh_med.json               # 评估数据（20个问题）
│
├── src/
│   ├── train.py                      # 训练脚本
│   ├── evaluate.py                   # ChatGPT评估脚本
│   └── inference.py                  # 推理脚本
│
├── scripts/
│   ├── download_model.py             # 模型下载
│   └── download_medical_dataset.py   # 医疗数据集下载
│
├── models/
│   ├── baseline/
│   │   └── Qwen3-4B/                 # 基础模型（上传时由于过大删除，使用时需重新下载）
│   └── ollama                        
│
├── results/
│   ├── training/
│   │   └── qwen3-4b-med-qlora/      # 训练后的模型（权重因为太大了被我剪贴出去了）
│   └── evaluation/                   # 评估结果
│
└── LLaMA-Factory/                    # 训练框架
```

## 环境要求

- Python 3.10+
- CUDA 11.8+ (推荐使用GPU)
- 至少16GB GPU显存 (使用4-bit量化)

## 安装步骤

### 1. 安装LLaMA-Factory

```bash
cd LLaMA-Factory
pip install -e ".[torch,metrics]"
```

### 2. 验证安装

```bash
llamafactory-cli version
python -c "import torch; print(torch.cuda.is_available())"
```

### 3. 配置环境变量（用于ChatGPT评估）

```bash
# Windows PowerShell
$env:OPENAI_API_KEY="your-api-key"
$env:OPENAI_BASE_URL="https://api.shubiaobiao.cn/v1/"

# Linux/Mac
export OPENAI_API_KEY="your-api-key"
export OPENAI_BASE_URL="https://api.shubiaobiao.cn/v1/"
```

## 训练配置详情

配置文件：`configs/qwen_4b_optimized.yaml`

### 核心参数

```yaml
# Model
model_name_or_path: Qwen/Qwen3-4B

# Dataset
dataset: med_sft                 # Huatuo26M-Lite medical dataset
max_samples: 30000               # Training samples (adjustable)

# LoRA Configuration
lora_rank: 16                    # Low-rank dimension
lora_alpha: 32                   # Scaling factor (2x rank)
lora_dropout: 0.05

# Training
num_train_epochs: 2.0            # Training epochs (adjustable)

# Optimization
per_device_train_batch_size: 2
gradient_accumulation_steps: 8   # Effective batch size: 16
learning_rate: 2.0e-5
lr_scheduler_type: cosine
warmup_ratio: 0.1

# Memory Efficiency
quantization_bit: 4              # 4-bit quantization
bf16: true                       # Mixed precision training

# Output
output_dir: results/training/qwen3-4b-med-qlora
```

### 参数说明

- **lora_rank=16**: 平衡性能和训练效率
- **lora_alpha=32**: 2倍rank的标准配置
- **max_samples**: 训练样本数（当前配置：30,000）
- **num_train_epochs**: 训练轮数（当前配置：2轮）
- **batch_size=2×8=16**: 适配16GB显存的有效批次大小

## 使用方法

### 方式1: 使用统一入口（推荐）

```bash
# 下载数据集
python main.py download

# 训练模型
python main.py train

# 评估模型
python main.py evaluate

# 交互式推理
python main.py inference --interactive

# 批量推理
python main.py inference --batch --input questions.txt --output answers.txt
```

### 方式2: 使用独立脚本

```bash
# 下载数据
python scripts/download_medical_dataset.py

# 训练
python src/train.py

# 评估
python src/evaluate.py

# 推理
python src/inference.py
```

### 方式3: 使用LLaMA-Factory CLI

```bash
# 训练
llamafactory-cli train configs/qwen_4b_optimized.yaml

# 查看帮助
llamafactory-cli --help
```

## 训练流程

### 1. 下载数据集

```bash
python main.py download
```

或者：

```bash
python scripts/download_medical_dataset.py
```

数据将保存到：
- 训练数据：`data/train/med_sft/huatuo26m-lite.jsonl`
- 评估数据：`data/eval/zh_med.json`

### 2. 开始训练

```bash
python main.py train
```

训练时间：
- 取决于配置的样本数和训练轮数
- 步数 = (样本数 / 有效batch_size) × 轮数
- 有效batch_size = 2 × 8 = 16
- 参考：30,000样本 × 2轮 ≈ 3,750步，预计120-180分钟

### 3. 监控训练

训练日志保存在：`results/training/qwen3-4b-med-qlora/`

查看TensorBoard：
```bash
tensorboard --logdir results/training/qwen3-4b-med-qlora
```

### 4. 模型评估

```bash
python main.py evaluate
```

评估方法（基于PDF 2.3节要求）：
1. 使用data/eval/zh_med.json中的标准参考答案作为baseline
2. 使用微调模型生成答案
3. 使用ChatGPT比较两个答案的质量

评估维度：
- Helpfulness（有用性）
- Relevance（相关性）
- Accuracy（准确性）
- Level of details（详细程度）

结果保存在：`results/evaluation/`

### 5. 模型推理

```bash
# 交互式对话
python main.py inference --interactive

# 批量推理
python main.py inference --batch --input questions.txt --output answers.txt
```

## 数据集信息

### Huatuo26M-Lite训练集
- **来源**: FreedomIntelligence/Huatuo26M-Lite
- **数据集规模**: 约26,000个医疗问答对
- **使用样本**: 可在配置文件中调整（当前：30,000）
- **格式**: JSONL格式，包含instruction、input和output字段
- **内容**: 中文医疗咨询、疾病诊断、治疗方案、健康建议等
- **特点**: 高质量医疗专业数据，覆盖多个医学领域

### 评估数据集
- **位置**: `data/eval/zh_med.json`
- **样本数**: 20个测试问题
- **格式**: `[[问题, 标准答案], ...]`
- **说明**: 每个样本包含问题和标准参考答案，评估时使用标准答案作为baseline与微调模型生成的答案进行对比
- **覆盖领域**: 内科、外科、儿科、妇科、中医等

### 实际效果
- ✅ 医疗领域问答准确性显著提升（55%问题表现更好）
- ✅ 生成更结构化和详细的医学解释
- ✅ 对医学概念的理解更加深入
- ✅ 提供更全面的健康建议和实用指导
- ⚠️ 在伦理考量和高度专业化知识方面仍有改进空间（30%问题表现较差）

## 生成参数优化

为了生成更详细和高质量的医疗回答，本项目使用了优化的生成参数：

```python
generation_config = {
    "max_new_tokens": 2048,      # 最大生成长度，允许详细的医疗回答
    "do_sample": True,           # 启用采样以增加多样性
    "temperature": 0.8,          # 控制随机性，增加表达多样性
    "top_p": 0.95,               # 核采样参数，保留更多可能的token
    "top_k": 0,                  # 不限制候选token数量
    "num_beams": 1,              # 使用采样而非束搜索
    "repetition_penalty": 1.05,  # 重复惩罚，允许必要的重复表达
    "no_repeat_ngram_size": 0,   # 不限制n-gram重复
    "early_stopping": False      # 不提前停止，让模型充分表达
}
```

这些参数确保模型生成：
- 详细的医疗回答（max_new_tokens=2048）
- 自然多样的表达（temperature=0.8, top_p=0.95）
- 充分的内容表达（early_stopping=False）

## 常见问题

### Q1: GPU显存不足

**解决方案**：
```yaml
# 修改configs/qwen_4b_optimized.yaml
per_device_train_batch_size: 1
gradient_accumulation_steps: 16
```

### Q2: 数据集下载失败

**解决方案**：
```bash
# 使用HuggingFace镜像
export HF_ENDPOINT=https://hf-mirror.com
python main.py download
```

### Q3: 训练中断如何恢复

LLaMA-Factory会自动保存检查点，重新运行训练命令即可从最新检查点恢复：
```bash
python main.py train
```

### Q4: 如何调整训练参数

编辑 `configs/qwen_4b_optimized.yaml`：
- 调整样本数：修改 `max_samples`（如：30000、50000等）
- 调整训练轮数：修改 `num_train_epochs`（如：1.0、2.0等）
- 调整学习率：修改 `learning_rate`

**实验建议**：
- 方案1：2轮 × 30,000样本（当前配置）
- 方案2：1轮 × 50,000样本（更多数据，更快训练）
- 方案3：3轮 × 22,500样本（更多迭代，可能过拟合）

### Q5: 如何使用自定义数据

1. 准备JSONL格式数据，包含instruction、input、output字段
2. 将数据放在`data/train/med_sft/`目录
3. 更新`data/dataset_info.json`配置
4. 运行训练命令

## 技术细节

### QLoRA原理

QLoRA = 4-bit量化 + LoRA微调

1. **4-bit量化**：使用NF4量化将模型权重压缩到4-bit
2. **LoRA**：在量化模型上添加低秩适配器进行微调
3. **优势**：大幅降低显存占用，同时保持微调效果

### LoRA参数说明

- **rank (r)**: LoRA矩阵的秩，控制可训练参数量
  - 越大效果越好但训练越慢
  - 本项目使用：16

- **alpha (α)**: LoRA的缩放因子
  - 通常设为rank的2倍
  - 本项目使用：32

- **target modules**: 应用LoRA的目标层
  - 本项目：all（所有线性层）

### 训练策略

1. **灵活配置**：支持调整训练轮数和样本数以优化效果
2. **数据采样**：可使用部分或全部数据集（通过max_samples控制）
3. **学习率调度**：Cosine调度器，带10%预热
4. **梯度累积**：模拟更大的batch size（有效batch_size=16）
5. **混合精度**：使用BF16加速训练
6. **实验对比**：建议尝试不同配置组合找到最优方案

## 评估方法

本项目严格遵循PDF 2.3节的评估要求：

### 评估流程

1. **使用标准答案作为baseline**：直接从data/eval/zh_med.json读取标准参考答案
2. **生成微调答案**：使用训练后的Qwen3-4B模型
3. **质量比较**：使用ChatGPT评估两个答案

### 评估维度

- **Helpfulness**: 答案的有用性和实用性
- **Relevance**: 与医疗问题的相关性
- **Accuracy**: 医学知识的准确性和专业性
- **Level of details**: 回答的详细程度和全面性

### 评估结果

评估结果保存在 `results/evaluation/` 目录，包含：
- 详细的评估报告（JSON格式）
- 每个问题的对比分析
- ChatGPT的评估理由和建议

## 许可证

本项目采用 MIT 许可证开源。详见 [LICENSE](LICENSE) 文件。

## 参考文献

1. Dettmers, T., et al. (2023). QLoRA: Efficient Finetuning of Quantized LLMs.
2. Hu, E. J., et al. (2021). LoRA: Low-Rank Adaptation of Large Language Models.
3. Qwen Team. (2024). Qwen Technical Report.
4. LLaMA-Factory: https://github.com/hiyouga/LLaMA-Factory
5. Huatuo26M: https://huggingface.co/datasets/FreedomIntelligence/Huatuo26M-Lite
