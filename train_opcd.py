import argparse

from opcd.opcd_trainer import OPCDTrainer
from opcd.utils import OPCDConfig, init_logging, set_seed


def parse_args() -> OPCDConfig:
    parser = argparse.ArgumentParser(
        description="On-Policy Context Distillation (OPCD) 训练脚本"
    )
    parser.add_argument(
        "--train_path",
        type=str,
        required=True,
        help="训练数据 JSONL 文件路径（需包含 input 与 context 字段）",
    )
    parser.add_argument(
        "--student_model_name_or_path",
        type=str,
        required=True,
        help="学生模型名称或本地路径（HuggingFace Transformers 格式）",
    )
    parser.add_argument(
        "--teacher_model_name_or_path",
        type=str,
        default=None,
        help=(
            "教师模型名称或本地路径；"
            "若不指定，则默认与学生相同但会加载为一份冻结副本"
        ),
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="训练完成后保存学生模型与 tokenizer 的目录",
    )

    parser.add_argument(
        "--max_steps",
        type=int,
        default=200,
        help="训练总步数（on-policy，每步重新采样学生输出）",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=2,
        help="每步从数据集中随机采样的样本数",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=32,
        help="学生在每个样本上生成的最大新 token 数",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=5e-6,
        help="学习率",
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=0.0,
        help="权重衰减系数",
    )
    parser.add_argument(
        "--warmup_steps",
        type=int,
        default=0,
        help="学习率 warmup 步数",
    )
    parser.add_argument(
        "--logging_steps",
        type=int,
        default=10,
        help="每多少步打印一次平均 loss",
    )

    parser.add_argument(
        "--top_k",
        type=int,
        default=128,
        help="反向 KL 近似中使用的 top-k token 数",
    )
    parser.add_argument(
        "--max_input_length",
        type=int,
        default=512,
        help="编码 input x 时的最大长度",
    )
    parser.add_argument(
        "--max_context_length",
        type=int,
        default=1024,
        help="编码 context c 时的最大长度",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机种子",
    )

    args = parser.parse_args()

    return OPCDConfig(
        train_path=args.train_path,
        student_model_name_or_path=args.student_model_name_or_path,
        teacher_model_name_or_path=args.teacher_model_name_or_path,
        output_dir=args.output_dir,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        logging_steps=args.logging_steps,
        top_k=args.top_k,
        max_input_length=args.max_input_length,
        max_context_length=args.max_context_length,
        seed=args.seed,
    )


def main() -> None:
    init_logging()
    config = parse_args()
    set_seed(config.seed)
    config.ensure_output_dir()

    trainer = OPCDTrainer(config)
    trainer.train()


if __name__ == "__main__":
    main()

