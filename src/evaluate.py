"""
使用ChatGPT作为评估器的模型评估脚本 - 医疗领域
按照PDF 2.3节要求实现正确的评估流程
评估Huatuo26M-Lite中文医疗数据集微调后的模型性能
"""

import json
import os
import sys
from pathlib import Path
from typing import List, Dict, Tuple
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from datetime import datetime
import time
from openai import OpenAI

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))


class ChatGPTEvaluator:
    """使用ChatGPT进行评估的评估器"""
    
    def __init__(self, 
                 finetuned_model_path: str,
                 pretrained_model_path: str,
                 api_key: str,
                 base_url: str,
                 model_name: str = "chatgpt-4o-latest"):
        """
        初始化评估器
        
        Args:
            finetuned_model_path: 微调模型路径（LoRA适配器）
            pretrained_model_path: 预训练模型路径（用于加载微调模型的基础）
            api_key: OpenAI API密钥
            base_url: API基础URL
            model_name: ChatGPT模型名称
        """
        self.finetuned_model_path = finetuned_model_path
        self.pretrained_model_path = pretrained_model_path
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        print(f"使用设备: {self.device}")
        print(f"预训练模型路径: {pretrained_model_path}")
        print(f"LoRA适配器路径: {finetuned_model_path}")
        print(f"ChatGPT评估模型: {model_name}")
        
        # 初始化OpenAI客户端
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url
        )
        self.chatgpt_model = model_name
        
        # 加载tokenizer
        print("\n加载tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            pretrained_model_path,
            trust_remote_code=True
        )
        
        # 加载微调模型（预训练模型 + LoRA适配器）
        print("\n加载微调模型（预训练模型 + LoRA适配器）...")
        self.finetuned_model = AutoModelForCausalLM.from_pretrained(
            pretrained_model_path,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map="auto",
            trust_remote_code=True
        )
        self.finetuned_model = PeftModel.from_pretrained(
            self.finetuned_model,
            finetuned_model_path
        )
        self.finetuned_model.eval()
        
        print("\n模型加载完成！")
    
    
    def generate_finetuned_response(self, question: str) -> str:
        """
        使用微调模型生成回答
        
        Args:
            question: 问题
            
        Returns:
            生成的回答
        """
        # 构建对话格式 - 优化系统提示词以鼓励详细回答
        messages = [
            {"role": "system", "content": """你是一个专业的医疗健康顾问。请提供准确、全面、详细的医疗健康咨询和建议。在回答时：
1. 逐点列举关键信息，确保覆盖问题的各个方面
2. 每个要点都提供具体说明和解释
3. 使用专业但易懂的语言
4. 确保回答完整、详细，不要过于简短"""},
            {"role": "user", "content": question}
        ]
        
        # 应用聊天模板
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        # Tokenize
        inputs = self.tokenizer([text], return_tensors="pt").to(self.finetuned_model.device)
        
        # 生成（优化参数以提升答案质量 - 降低随机性，强制详细回答）
        with torch.no_grad():
            outputs = self.finetuned_model.generate(
                **inputs,
                max_new_tokens=2048,      # 保持2048，允许生成详细的医疗回答
                min_length=512,           # 新增：强制至少生成512个token，避免过短回答
                do_sample=True,           # 启用采样
                temperature=0.3,          # 降低到0.3，获得更确定、更专业的输出
                top_p=0.9,                # 降低到0.9，进一步聚焦高概率token
                top_k=0,                  # 不限制top_k
                num_beams=1,              # 使用采样
                repetition_penalty=1.15,  # 提高到1.15，避免重复但鼓励详细展开
                no_repeat_ngram_size=0,   # 不限制n-gram重复
                early_stopping=False,     # 不提前停止
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )
        
        # 解码
        response = self.tokenizer.decode(
            outputs[0][inputs['input_ids'].shape[1]:],
            skip_special_tokens=True
        )
        
        return response.strip()
    
    def evaluate_with_chatgpt(self, question: str, reference_answer: str, 
                             finetuned_answer: str, max_retries: int = 3) -> Dict:
        """
        使用ChatGPT评估两个答案的质量
        
        Args:
            question: 问题
            reference_answer: 标准参考答案
            finetuned_answer: 微调模型答案
            max_retries: 最大重试次数
            
        Returns:
            评估结果字典
        """
        # 构建评估prompt（盲评：不透露哪个是微调模型）
        # 注意：Assistant 1 = 标准答案, Assistant 2 = 微调模型
        # ChatGPT只需要判断哪个助手的回答更好
        evaluation_prompt = f"""请你作为一个专业的医疗评估专家，对以下两个AI助手针对同一医疗健康问题的回答进行评估。

评估标准：
1. 专业性：回答是否符合医疗专业知识和医学规范
2. 准确性：医学概念、术语和建议是否准确
3. 完整性：回答是否全面、详细
4. 实用性：回答是否对患者或咨询者有实际帮助

请客观、公正地比较两个回答，不要因为回答的长短或位置而产生偏见。如果两个回答质量相近，请选择"相当"。

问题：{question}

助手1的回答：{reference_answer}

助手2的回答：{finetuned_answer}

请先详细分析两个回答的优缺点，然后在最后一行输出你的判断（只输出以下三个选项之一）：
- "助手1" 如果第一个助手的回答明显更好
- "助手2" 如果第二个助手的回答明显更好
- "相当" 如果两个回答质量相近"""
        
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.chatgpt_model,
                    messages=[
                        {"role": "user", "content": evaluation_prompt}
                    ],
                    temperature=0.3,  # 降低温度以获得更一致的评估
                    max_tokens=1000
                )
                
                evaluation_text = response.choices[0].message.content.strip()
                
                # 打印ChatGPT完整原始回复用于分析
                print("\n" + "="*80)
                print("ChatGPT完整原始回复:")
                print("="*80)
                print(evaluation_text)
                print("="*80 + "\n")
                
                # 解析判断结果
                judgment = self._parse_judgment(evaluation_text)
                
                return {
                    "evaluation_text": evaluation_text,
                    "judgment": judgment,
                    "success": True
                }
            except Exception as e:
                print(f"  ChatGPT评估失败 (尝试 {attempt + 1}/{max_retries}): {e}")
                if attempt < max_retries - 1:
                    time.sleep(2)
                else:
                    return {
                        "evaluation_text": f"[评估失败: {str(e)}]",
                        "judgment": "error",
                        "success": False
                    }
    
    def _parse_judgment(self, evaluation_text: str) -> str:
        """
        从评估文本中解析判断结果
        
        Args:
            evaluation_text: ChatGPT的评估文本
            
        Returns:
            判断结果: "better", "worse", "equal", 或 "unknown"
        """
        text_lower = evaluation_text.lower().strip()
        
        # 查找最后一行
        lines = evaluation_text.strip().split('\n')
        last_line = lines[-1].strip() if lines else ""
        last_line_lower = last_line.lower()
        
        # 查找助手1或助手2（中文）或Assistant 1或Assistant 2（英文），然后转换为better/worse/equal
        # Assistant 1 = baseline, Assistant 2 = fine-tuned
        # 如果助手1/Assistant 1更好 → worse（微调模型表现更差）
        # 如果助手2/Assistant 2更好 → better（微调模型表现更好）
        # 如果相当/equal → equal（两者质量相近）
        
        # 优先检查最后一行（中文）
        if "助手1" in last_line or "助手 1" in last_line:
            return "worse"
        elif "助手2" in last_line or "助手 2" in last_line:
            return "better"
        elif "相当" in last_line:
            return "equal"
        # 检查最后一行（英文）
        elif "assistant 1" in last_line_lower:
            return "worse"
        elif "assistant 2" in last_line_lower:
            return "better"
        elif "equal" in last_line_lower:
            return "equal"
        else:
            # 如果最后一行没有，尝试在整个文本中查找（中文）
            if "助手1" in evaluation_text or "助手 1" in evaluation_text:
                return "worse"
            elif "助手2" in evaluation_text or "助手 2" in evaluation_text:
                return "better"
            elif "相当" in evaluation_text:
                return "equal"
            # 尝试在整个文本中查找（英文）
            elif "assistant 1" in text_lower:
                return "worse"
            elif "assistant 2" in text_lower:
                return "better"
            elif "equal" in text_lower:
                return "equal"
            else:
                return "unknown"
    
    def evaluate_on_dataset(self, test_data: List[Tuple[str, str]]) -> Dict:
        """
        在测试集上评估
        
        Args:
            test_data: 测试数据，格式为 [(问题, 标准答案), ...]
            
        Returns:
            评估结果
        """
        results = {
            "questions": [],
            "reference_answers": [],
            "finetuned_answers": [],
            "evaluations": [],
            "judgments": [],
            "statistics": {
                "better": 0,
                "worse": 0,
                "equal": 0,
                "unknown": 0,
                "error": 0
            }
        }
        
        total_questions = len(test_data)
        print(f"\n开始评估，共 {total_questions} 个问题...")
        print("=" * 80)
        
        # 记录总体开始时间
        overall_start_time = time.time()
        
        for idx, (question, reference_answer) in enumerate(test_data, 1):
            # 计算预计剩余时间
            if idx > 1:
                elapsed_time = time.time() - overall_start_time
                avg_time_per_question = elapsed_time / (idx - 1)
                remaining_questions = total_questions - idx + 1
                estimated_remaining_time = avg_time_per_question * remaining_questions
                eta_minutes = int(estimated_remaining_time // 60)
                eta_seconds = int(estimated_remaining_time % 60)
                print(f"\n[{idx}/{total_questions}] 进度: {(idx-1)/total_questions*100:.1f}% | 预计剩余时间: {eta_minutes}分{eta_seconds}秒")
            else:
                print(f"\n[{idx}/{total_questions}] 进度: 0.0%")
            
            print(f"问题: {question[:60]}...")
            
            # 步骤1: 使用标准答案作为baseline（无需生成）
            print("  步骤1/2: 使用标准答案作为baseline")
            print(f"    标准答案预览: {reference_answer[:100]}...")
            
            # 步骤2: 微调模型生成答案
            print("  步骤2/2: 微调模型生成答案...", end=" ", flush=True)
            start_time = time.time()
            finetuned_answer = self.generate_finetuned_response(question)
            finetuned_time = time.time() - start_time
            print(f"✓ ({finetuned_time:.1f}s)")
            print(f"    答案预览: {finetuned_answer[:100]}...")
            
            # 步骤3: ChatGPT评估比较
            print("  ChatGPT评估比较...", end=" ", flush=True)
            start_time = time.time()
            evaluation = self.evaluate_with_chatgpt(question, reference_answer, finetuned_answer)
            eval_time = time.time() - start_time
            print(f"✓ ({eval_time:.1f}s)")
            print(f"    判断结果: {evaluation['judgment']}")
            
            # 保存结果
            results["questions"].append(question)
            results["reference_answers"].append(reference_answer)
            results["finetuned_answers"].append(finetuned_answer)
            results["evaluations"].append(evaluation["evaluation_text"])
            results["judgments"].append(evaluation["judgment"])
            
            # 更新统计
            judgment = evaluation["judgment"]
            if judgment in results["statistics"]:
                results["statistics"][judgment] += 1
            
            # 显示当前统计
            print(f"  当前统计: 更好={results['statistics']['better']}, 更差={results['statistics']['worse']}, 相当={results['statistics']['equal']}")
            print("-" * 80)
        
        # 计算总耗时
        total_time = time.time() - overall_start_time
        total_minutes = int(total_time // 60)
        total_seconds = int(total_time % 60)
        
        # 计算百分比
        total = len(test_data)
        results["statistics"]["total"] = total
        results["statistics"]["better_rate"] = results["statistics"]["better"] / total * 100
        results["statistics"]["worse_rate"] = results["statistics"]["worse"] / total * 100
        results["statistics"]["equal_rate"] = results["statistics"]["equal"] / total * 100
        results["statistics"]["total_time"] = f"{total_minutes}分{total_seconds}秒"
        results["statistics"]["avg_time_per_question"] = f"{total_time/total:.1f}秒"
        
        print(f"\n总耗时: {total_minutes}分{total_seconds}秒")
        print(f"平均每题: {total_time/total:.1f}秒")
        
        return results
    
    def save_results(self, results: Dict, output_dir: str):
        """
        保存评估结果
        
        Args:
            results: 评估结果
            output_dir: 输出目录
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # 保存详细结果（JSON）
        output_file = os.path.join(output_dir, "chatgpt_evaluation_results.json")
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"\n评估结果已保存到: {output_file}")
        
        # 生成评估报告（文本）
        report_file = os.path.join(output_dir, "chatgpt_evaluation_report.txt")
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write("ChatGPT评估报告\n")
            f.write("=" * 80 + "\n\n")
            f.write(f"评估时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"测试问题数: {results['statistics']['total']}\n")
            f.write(f"微调模型: {self.finetuned_model_path}\n")
            f.write(f"ChatGPT模型: {self.chatgpt_model}\n")
            f.write("\n" + "=" * 80 + "\n")
            f.write("评估统计\n")
            f.write("=" * 80 + "\n\n")
            f.write(f"Fine-tuned模型更好: {results['statistics']['better']} ({results['statistics']['better_rate']:.1f}%)\n")
            f.write(f"Fine-tuned模型更差: {results['statistics']['worse']} ({results['statistics']['worse_rate']:.1f}%)\n")
            f.write(f"两者相当: {results['statistics']['equal']} ({results['statistics']['equal_rate']:.1f}%)\n")
            f.write(f"无法判断: {results['statistics']['unknown']}\n")
            f.write(f"评估错误: {results['statistics']['error']}\n")
            f.write("\n" + "=" * 80 + "\n")
            f.write("详细评估结果\n")
            f.write("=" * 80 + "\n\n")
            
            for idx in range(len(results['questions'])):
                f.write(f"问题 {idx + 1}:\n")
                f.write(f"{results['questions'][idx]}\n\n")
                
                f.write("标准参考答案（Baseline）:\n")
                f.write(f"{results['reference_answers'][idx]}\n\n")
                
                f.write("微调模型答案:\n")
                f.write(f"{results['finetuned_answers'][idx]}\n\n")
                
                f.write("ChatGPT评估:\n")
                f.write(f"{results['evaluations'][idx]}\n\n")
                
                f.write(f"判断结果: {results['judgments'][idx]}\n")
                f.write("-" * 80 + "\n\n")
        
        print(f"评估报告已保存到: {report_file}")
        
        # 生成简洁的统计摘要
        summary_file = os.path.join(output_dir, "evaluation_summary.txt")
        with open(summary_file, 'w', encoding='utf-8') as f:
            f.write("评估统计摘要\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"总问题数: {results['statistics']['total']}\n\n")
            f.write(f"Fine-tuned模型表现:\n")
            f.write(f"  更好: {results['statistics']['better']} ({results['statistics']['better_rate']:.1f}%)\n")
            f.write(f"  更差: {results['statistics']['worse']} ({results['statistics']['worse_rate']:.1f}%)\n")
            f.write(f"  相当: {results['statistics']['equal']} ({results['statistics']['equal_rate']:.1f}%)\n")
            f.write(f"  无法判断: {results['statistics']['unknown']}\n")
            f.write(f"  评估错误: {results['statistics']['error']}\n")
        
        print(f"统计摘要已保存到: {summary_file}")


def load_test_data(test_file: str) -> List[Tuple[str, str]]:
    """
    加载测试数据
    
    Args:
        test_file: 测试文件路径
        
    Returns:
        测试数据列表
    """
    with open(test_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 数据格式: [[问题, 答案], ...]
    return [(item[0], item[1]) for item in data]


def main():
    """主函数"""
    # 配置路径
    pretrained_model_path = "models/baseline/Qwen3-4B"  # 预训练模型路径（用于加载微调模型）
    finetuned_model_path = "results/training/qwen3-4b-med-qlora"  # LoRA适配器路径
    test_data_file = "data/eval/zh_med.json"
    output_dir = f"results/evaluation/chatgpt_eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    # ChatGPT API配置 - 从环境变量读取
    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1/")
    model_name = os.getenv("OPENAI_MODEL", "gpt-4o")
    
    # 检查API密钥是否设置
    if not api_key:
        print("\n错误: 未设置OPENAI_API_KEY环境变量")
        print("\n请设置环境变量后再运行评估:")
        print("\nWindows PowerShell:")
        print('  $env:OPENAI_API_KEY="your-api-key"')
        print('  $env:OPENAI_BASE_URL="https://api.openai.com/v1/"  # 可选')
        print("\nLinux/Mac:")
        print('  export OPENAI_API_KEY="your-api-key"')
        print('  export OPENAI_BASE_URL="https://api.openai.com/v1/"  # 可选')
        return
    
    # 检查路径
    if not os.path.exists(pretrained_model_path):
        print(f"错误: 预训练模型路径不存在: {pretrained_model_path}")
        return
    
    if not os.path.exists(finetuned_model_path):
        print(f"错误: LoRA适配器路径不存在: {finetuned_model_path}")
        return
    
    if not os.path.exists(test_data_file):
        print(f"错误: 测试数据文件不存在: {test_data_file}")
        return
    
    # 加载测试数据
    print("加载测试数据...")
    test_data = load_test_data(test_data_file)
    print(f"加载了 {len(test_data)} 个测试问题")
    
    # 完整评估模式：使用所有20个问题
    print(f"完整评估模式：评估所有 {len(test_data)} 个问题")
    
    # 创建评估器
    evaluator = ChatGPTEvaluator(
        finetuned_model_path=finetuned_model_path,
        pretrained_model_path=pretrained_model_path,
        api_key=api_key,
        base_url=base_url,
        model_name=model_name
    )
    
    # 执行评估
    results = evaluator.evaluate_on_dataset(test_data)
    
    # 保存结果
    evaluator.save_results(results, output_dir)
    
    # 打印统计摘要
    print("\n" + "=" * 80)
    print("评估完成！统计摘要:")
    print("=" * 80)
    print(f"总问题数: {results['statistics']['total']}")
    print(f"Fine-tuned模型更好: {results['statistics']['better']} ({results['statistics']['better_rate']:.1f}%)")
    print(f"Fine-tuned模型更差: {results['statistics']['worse']} ({results['statistics']['worse_rate']:.1f}%)")
    print(f"两者相当: {results['statistics']['equal']} ({results['statistics']['equal_rate']:.1f}%)")
    print(f"无法判断: {results['statistics']['unknown']}")
    print(f"评估错误: {results['statistics']['error']}")
    print(f"\n结果保存在: {output_dir}")


if __name__ == "__main__":
    main()
