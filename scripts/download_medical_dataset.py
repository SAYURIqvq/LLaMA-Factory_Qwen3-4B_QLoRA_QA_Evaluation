"""
下载并处理 Huatuo26M-Lite 中文医疗数据集
从 Hugging Face 下载数据集并转换为 LLaMA-Factory 所需的格式
"""

import os
import json
from datasets import load_dataset
from pathlib import Path

def download_and_process_huatuo():
    """下载 Huatuo26M-Lite 数据集并处理为 JSONL 格式"""
    
    print("=" * 60)
    print("开始下载 Huatuo26M-Lite 数据集...")
    print("=" * 60)
    
    # 设置输出目录
    output_dir = Path("data/train/med_sft")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        # 从 Hugging Face 下载数据集
        print("\n正在从 Hugging Face 下载数据集...")
        print("数据集: FreedomIntelligence/Huatuo26M-Lite")
        
        dataset = load_dataset(
            "FreedomIntelligence/Huatuo26M-Lite",
            split="train",
            trust_remote_code=True
        )
        
        print(f"✓ 数据集下载成功！总样本数: {len(dataset)}")
        
        # 转换为 LLaMA-Factory 格式
        print("\n正在转换数据格式...")
        
        output_file = output_dir / "huatuo26m-lite.jsonl"
        converted_count = 0
        
        with open(output_file, 'w', encoding='utf-8') as f:
            for idx, example in enumerate(dataset):
                # Huatuo26M-Lite 数据格式转换
                # 根据实际数据集字段调整
                if 'instruction' in example and 'output' in example:
                    instruction = example['instruction']
                    output = example['output']
                elif 'question' in example and 'answer' in example:
                    instruction = example['question']
                    output = example['answer']
                elif 'input' in example and 'target' in example:
                    instruction = example['input']
                    output = example['target']
                else:
                    # 尝试其他可能的字段名
                    print(f"警告: 样本 {idx} 字段格式未知，跳过")
                    continue
                
                # 构建 LLaMA-Factory 格式
                item = {
                    "instruction": instruction,
                    "input": "",
                    "output": output
                }
                
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
                converted_count += 1
                
                # 进度显示
                if (idx + 1) % 1000 == 0:
                    print(f"  已处理: {idx + 1}/{len(dataset)} 样本")
        
        print(f"\n✓ 数据转换完成！")
        print(f"  - 总样本数: {len(dataset)}")
        print(f"  - 成功转换: {converted_count}")
        print(f"  - 输出文件: {output_file}")
        
        # 创建数据集信息文件
        dataset_info = {
            "med_sft": {
                "file_name": "huatuo26m-lite.jsonl",
                "formatting": "alpaca",
                "columns": {
                    "prompt": "instruction",
                    "query": "input",
                    "response": "output"
                },
                "tags": {
                    "role_tag": "instruction",
                    "content_tag": "input",
                    "user_tag": "user",
                    "assistant_tag": "assistant"
                }
            }
        }
        
        info_file = output_dir / "dataset_info.json"
        with open(info_file, 'w', encoding='utf-8') as f:
            json.dump(dataset_info, f, ensure_ascii=False, indent=2)
        
        print(f"  - 配置文件: {info_file}")
        
        # 显示数据集样例
        print("\n" + "=" * 60)
        print("数据集样例:")
        print("=" * 60)
        
        with open(output_file, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                if i >= 3:  # 显示前3个样例
                    break
                example = json.loads(line)
                print(f"\n样例 {i+1}:")
                print(f"指令: {example['instruction'][:100]}...")
                print(f"输出: {example['output'][:100]}...")
        
        print("\n" + "=" * 60)
        print("数据集下载和处理完成！")
        print("=" * 60)
        
        return True
        
    except Exception as e:
        print(f"\n✗ 错误: {str(e)}")
        print("\n可能的解决方案:")
        print("1. 检查网络连接")
        print("2. 确认 Hugging Face 数据集名称正确")
        print("3. 尝试手动下载数据集")
        print("4. 检查 datasets 库是否正确安装")
        return False

def main():
    """主函数"""
    print("\n" + "=" * 60)
    print("Huatuo26M-Lite 医疗数据集下载工具")
    print("=" * 60)
    
    # 检查必要的库
    try:
        import datasets
        print(f"✓ datasets 库版本: {datasets.__version__}")
    except ImportError:
        print("✗ 错误: 未安装 datasets 库")
        print("请运行: pip install datasets")
        return
    
    # 下载和处理数据集
    success = download_and_process_huatuo()
    
    if success:
        print("\n下一步:")
        print("1. 检查 data/train/med_sft/ 目录中的数据文件")
        print("2. 更新 data/dataset_info.json 配置")
        print("3. 运行训练: python main.py train")
    else:
        print("\n数据集下载失败，请检查错误信息并重试")

if __name__ == "__main__":
    main()
