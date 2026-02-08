# 快速开始指南

5分钟快速上手中文医疗领域LLM微调项目。

## 一键开始

```bash
# 1. 安装依赖
cd LLaMA-Factory
pip install -e ".[torch,metrics]"

# 2. 下载数据集
cd ..
python main.py download

# 3. 训练模型
python main.py train

# 4. 评估模型
python main.py evaluate

# 5. 推理测试
python main.py inference
```

## 实际训练结果

本项目已完成训练，实际结果如下：

**训练配置**：
- 训练样本：30,000条医疗问答数据
- 训练轮数：3 epochs
- 总训练步数：5,346步
- 训练时长：7小时33分钟

**训练效果**：
- 初始loss：2.9827
- 最终loss：1.6163
- Loss下降：45.8%
- 评估结果：55%问题表现更好，30%更差，15%相当

## 环境要求

- Python 3.10+
- CUDA 11.8+
- GPU显存：至少16GB（使用4-bit量化）

## 主要命令

```bash
# 下载Huatuo26M-Lite医疗数据集
python main.py download

# 训练模型（使用QLoRA方法）
python main.py train

# 评估模型（需要设置OPENAI_API_KEY）
python main.py evaluate

# 交互式推理
python main.py inference --interactive

# 批量推理
python main.py inference --batch --input questions.txt --output answers.txt
```

## 配置文件

训练配置：`configs/qwen_4b_optimized.yaml`

核心参数：
- 模型：Qwen/Qwen3-4B
- 数据集：Huatuo26M-Lite（30,000样本）
- LoRA rank：16，alpha：32
- 批次大小：2 × 8 = 16（有效批次）
- 量化：4-bit NF4
- 混合精度：BF16

## 评估设置

```bash
# Windows PowerShell
$env:OPENAI_API_KEY="your-api-key"
$env:OPENAI_BASE_URL="https://api.shubiaobiao.cn/v1/"

# Linux/Mac
export OPENAI_API_KEY="your-api-key"
export OPENAI_BASE_URL="https://api.shubiaobiao.cn/v1/"
```

评估方法：
- 使用20个医疗测试问题
- 标准答案（来自data/eval/zh_med.json）作为baseline
- ChatGPT比较标准答案和微调模型答案的质量

## 项目结构

```
medical-llm-finetuning/
├── main.py                    # 统一入口
├── README.md                  # 详细文档
├── QUICKSTART.md              # 本文档
├── configs/                   # 训练配置
├── data/                      # 数据集
│   ├── train/med_sft/        # 训练数据
│   └── eval/zh_med.json      # 评估数据
├── src/                       # 源代码
│   ├── train.py              # 训练脚本
│   ├── evaluate.py           # 评估脚本
│   └── inference.py          # 推理脚本
├── results/                   # 训练结果
│   ├── training/             # 训练后的模型
│   └── evaluation/           # 评估结果
└── LLaMA-Factory/            # 微调框架
```

## 常见问题

### Q1: 数据集下载失败？
```bash
export HF_ENDPOINT=https://hf-mirror.com
python main.py download
```

### Q2: GPU显存不足？
修改`configs/qwen_4b_optimized.yaml`：
```yaml
per_device_train_batch_size: 1
gradient_accumulation_steps: 16
lora_rank: 8
```

### Q3: 训练中断如何恢复？
```bash
python main.py train  # 自动从检查点恢复
```

### Q4: 如何调整训练参数？
编辑`configs/qwen_4b_optimized.yaml`：
- `max_samples`: 训练样本数
- `num_train_epochs`: 训练轮数
- `learning_rate`: 学习率

## 预期时间

| 步骤 | 时间 | 说明 |
|------|------|------|
| 安装依赖 | 5-10分钟 | 首次安装 |
| 下载数据 | 3-5分钟 | Huatuo26M-Lite |
| 模型训练 | 7-8小时 | 30K样本×3轮 |
| 模型评估 | 5-10分钟 | 20个问题 |
| **总计** | **约8小时** | 完整流程 |

## 验证安装

```bash
# 检查Python版本
python --version  # 应该是 3.10+

# 检查CUDA
python -c "import torch; print(torch.cuda.is_available())"  # True

# 检查LLaMA-Factory
llamafactory-cli version
```

## 成功标志

✅ **数据下载成功**：
```bash
ls data/train/med_sft/  # 看到 huatuo26m-lite.jsonl
```

✅ **训练成功**：
```bash
ls results/training/qwen3-4b-med-qlora/  # 看到 adapter_model.safetensors
```

✅ **评估成功**：
```bash
ls results/evaluation/  # 看到 chatgpt_eval_* 目录
```

## 详细文档

- 📖 完整文档：[README.md](README.md)
- ⚙️ 训练配置：[configs/qwen_4b_optimized.yaml](configs/qwen_4b_optimized.yaml)

## 技术栈

- **基础模型**: Qwen/Qwen3-4B (4B参数)
- **微调框架**: LLaMA-Factory v0.9.4
- **微调方法**: QLoRA (4-bit量化 + LoRA)
- **训练数据**: Huatuo26M-Lite中文医疗问答
- **评估方法**: ChatGPT-based evaluation

## 参考文献

1. Dettmers, T., et al. (2023). QLoRA: Efficient Finetuning of Quantized LLMs.
2. Hu, E. J., et al. (2021). LoRA: Low-Rank Adaptation of Large Language Models.
3. Qwen Team. (2024). Qwen Technical Report.
4. LLaMA-Factory: https://github.com/hiyouga/LLaMA-Factory
5. Huatuo26M: https://huggingface.co/datasets/FreedomIntelligence/Huatuo26M-Lite
