"""
Huatuo26M-Lite中文医疗数据集微调项目 - 统一入口
整合训练、评估和推理功能
"""

import argparse
import sys
from pathlib import Path

# 添加src目录到路径
sys.path.insert(0, str(Path(__file__).parent / "src"))


def train_model(args):
    """训练模型"""
    from src.train import train_model as train_func
    print("\n" + "="*80)
    print("开始训练模型...")
    print("="*80)
    train_func()


def evaluate_model(args):
    """评估模型"""
    from src.evaluate import main as evaluate_main
    print("\n" + "="*80)
    print("开始评估模型...")
    print("="*80)
    evaluate_main()


def run_inference(args):
    """运行推理"""
    from src.inference import MedicalAssistant
    
    print("\n" + "="*80)
    print("启动医疗健康助手...")
    print("="*80)
    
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
        
        import json
        # 读取问题
        with open(args.input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
            questions = data.get("questions", [])
        
        # 批量推理
        assistant.batch_inference(questions, args.output_file)


def download_dataset(args):
    """下载医疗数据集"""
    from scripts.download_medical_dataset import main as download_main
    print("\n" + "="*80)
    print("开始下载Huatuo26M-Lite医疗数据集...")
    print("="*80)
    download_main()


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="Huatuo26M-Lite中文医疗数据集微调项目",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 下载数据集
  python main.py download
  
  # 训练模型
  python main.py train
  
  # 评估模型
  python main.py evaluate
  
  # 交互式推理
  python main.py inference --mode interactive
  
  # 批量推理
  python main.py inference --mode batch --input_file questions.json --output_file answers.json
        """
    )
    
    subparsers = parser.add_subparsers(dest="command", help="可用命令")
    
    # 下载数据集命令
    download_parser = subparsers.add_parser(
        "download",
        help="下载Huatuo26M-Lite医疗数据集"
    )
    
    # 训练命令
    train_parser = subparsers.add_parser(
        "train",
        help="训练模型"
    )
    
    # 评估命令
    evaluate_parser = subparsers.add_parser(
        "evaluate",
        help="评估模型性能"
    )
    
    # 推理命令
    inference_parser = subparsers.add_parser(
        "inference",
        help="运行模型推理"
    )
    inference_parser.add_argument(
        "--model_path",
        type=str,
        default="models/baseline/Qwen3-4B",
        help="基础模型路径"
    )
    inference_parser.add_argument(
        "--adapter_path",
        type=str,
        default="results/training/qwen3-4b-med-qlora",
        help="LoRA适配器路径"
    )
    inference_parser.add_argument(
        "--mode",
        type=str,
        choices=["interactive", "batch"],
        default="interactive",
        help="运行模式：interactive（交互式）或 batch（批量）"
    )
    inference_parser.add_argument(
        "--input_file",
        type=str,
        help="批量模式的输入文件（JSON格式）"
    )
    inference_parser.add_argument(
        "--output_file",
        type=str,
        help="批量模式的输出文件"
    )
    inference_parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="运行设备：cuda 或 cpu"
    )
    
    args = parser.parse_args()
    
    # 如果没有指定命令，显示帮助信息
    if not args.command:
        parser.print_help()
        return
    
    # 执行相应命令
    if args.command == "download":
        download_dataset(args)
    elif args.command == "train":
        train_model(args)
    elif args.command == "evaluate":
        evaluate_model(args)
    elif args.command == "inference":
        run_inference(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
