"""
模型推理脚本 - 医疗领域
支持交互式对话和批量推理
用于Huatuo26M-Lite中文医疗数据集微调后的模型
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import argparse
import json
from pathlib import Path


class MedicalAssistant:
    """医疗健康助手推理类"""
    
    def __init__(self, model_path: str, adapter_path: str = None, device: str = "cuda"):
        """
        初始化医疗健康助手
        
        Args:
            model_path: 基础模型路径
            adapter_path: LoRA适配器路径（可选）
            device: 运行设备
        """
        self.device = device if torch.cuda.is_available() else "cpu"
        print(f"使用设备: {self.device}")
        
        # 加载tokenizer
        print(f"加载tokenizer: {model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True
        )
        
        # 加载基础模型
        print(f"加载基础模型: {model_path}")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16 if self.device == "cuda" else torch.float32,
            device_map="auto" if self.device == "cuda" else None,
            trust_remote_code=True
        )
        
        # 如果提供了adapter路径，加载LoRA适配器
        if adapter_path:
            print(f"加载LoRA适配器: {adapter_path}")
            self.model = PeftModel.from_pretrained(self.model, adapter_path)
            self.model = self.model.merge_and_unload()  # 合并LoRA权重
            print("LoRA适配器已加载并合并")
        
        self.model.eval()
        print("模型加载完成！\n")
    
    def generate_response(
        self,
        question: str,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.8,
        repetition_penalty: float = 1.1
    ) -> str:
        """
        生成回答
        
        Args:
            question: 用户问题
            max_new_tokens: 最大生成token数
            temperature: 温度参数
            top_p: nucleus sampling参数
            repetition_penalty: 重复惩罚
            
        Returns:
            生成的回答
        """
        # 构建对话消息
        messages = [
            {
                "role": "system",
                "content": "你是一个专业的医疗健康顾问，请提供准确、详细的医疗健康咨询和建议。"
            },
            {
                "role": "user",
                "content": question
            }
        ]
        
        # 应用聊天模板
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        # Tokenize
        inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)
        
        # 生成回答
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )
        
        # 解码回答（只返回新生成的部分）
        response = self.tokenizer.decode(
            outputs[0][inputs['input_ids'].shape[1]:],
            skip_special_tokens=True
        )
        
        return response.strip()
    
    def interactive_chat(self):
        """交互式对话模式"""
        print("=" * 60)
        print("医疗健康助手交互式对话")
        print("=" * 60)
        print("输入 'quit' 或 'exit' 退出")
        print("输入 'clear' 清空对话历史")
        print("-" * 60)
        
        while True:
            try:
                # 获取用户输入
                question = input("\n用户: ").strip()
                
                if not question:
                    continue
                
                # 退出命令
                if question.lower() in ['quit', 'exit', '退出']:
                    print("\n再见！")
                    break
                
                # 清空历史命令
                if question.lower() in ['clear', '清空']:
                    print("\n对话历史已清空")
                    continue
                
                # 生成回答
                print("\n助手: ", end="", flush=True)
                response = self.generate_response(question)
                print(response)
                
            except KeyboardInterrupt:
                print("\n\n再见！")
                break
            except Exception as e:
                print(f"\n错误: {e}")
    
    def batch_inference(self, questions: list, output_file: str = None):
        """
        批量推理
        
        Args:
            questions: 问题列表
            output_file: 输出文件路径（可选）
        """
        results = []
        
        print(f"开始批量推理，共 {len(questions)} 个问题...")
        
        for i, question in enumerate(questions, 1):
            print(f"\n[{i}/{len(questions)}] 处理问题: {question[:50]}...")
            
            try:
                response = self.generate_response(question)
                results.append({
                    "question": question,
                    "answer": response
                })
                print(f"回答: {response[:100]}...")
            except Exception as e:
                print(f"错误: {e}")
                results.append({
                    "question": question,
                    "answer": f"生成失败: {e}"
                })
        
        # 保存结果
        if output_file:
            output_path = Path(output_file)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            
            print(f"\n结果已保存到: {output_file}")
        
        return results


def main():
    parser = argparse.ArgumentParser(description="医疗健康助手推理脚本")
    parser.add_argument(
        "--model_path",
        type=str,
        default="models/baseline/Qwen3-4B",
        help="基础模型路径"
    )
    parser.add_argument(
        "--adapter_path",
        type=str,
        default="results/training/qwen3-4b-med-qlora",
        help="LoRA适配器路径（可选）"
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["interactive", "batch"],
        default="interactive",
        help="运行模式：interactive（交互式）或 batch（批量）"
    )
    parser.add_argument(
        "--input_file",
        type=str,
        help="批量模式的输入文件（JSON格式，包含questions列表）"
    )
    parser.add_argument(
        "--output_file",
        type=str,
        help="批量模式的输出文件"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="运行设备：cuda 或 cpu"
    )
    
    args = parser.parse_args()
    
    # 初始化助手
    assistant = MedicalAssistant(
        model_path=args.model_path,
        adapter_path=args.adapter_path,
        device=args.device
    )
    
    # 根据模式运行
    if args.mode == "interactive":
        assistant.interactive_chat()
    else:
        if not args.input_file:
            print("错误: 批量模式需要指定 --input_file")
            return
        
        # 读取问题
        with open(args.input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
            questions = data.get("questions", [])
        
        # 批量推理
        assistant.batch_inference(questions, args.output_file)


if __name__ == "__main__":
    main()
