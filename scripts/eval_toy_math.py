import argparse
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from opcd.data import JSONLinesDataset
from opcd.utils import get_device


def extract_first_int(text: str) -> str | None:
    match = re.search(r"-?\d+", text)
    if match:
        return match.group(0)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="在 toy 数学数据上评估模型精度（支持有/无上下文）"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="被评估模型名称或本地路径（HuggingFace Transformers 格式）",
    )
    parser.add_argument(
        "--dataset_path",
        type=str,
        required=True,
        help="评估数据 JSONL 路径（需包含 input, context, answer 字段）",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=32,
        help="评估时生成的最大新 token 数",
    )
    parser.add_argument(
        "--with_context",
        type=str,
        default="false",
        help="是否在评估时拼接 context（true/false）",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=0,
        help="参与评估的样本数（0 表示使用全部样本）",
    )

    args = parser.parse_args()
    use_context = args.with_context.lower() in {"true", "1", "yes", "y"}

    device = get_device()
    dataset = JSONLinesDataset(args.dataset_path)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(args.model_path).to(
        device
    )
    model.eval()

    total = 0
    correct = 0

    num_to_eval = (
        len(dataset) if args.num_samples <= 0 else
        min(args.num_samples, len(dataset))
    )

    print(
        f"开始评估，样本数={num_to_eval}，"
        f"with_context={use_context}"
    )

    for idx in range(num_to_eval):
        sample = dataset[idx]
        if use_context and sample.context.strip():
            prompt = sample.context.strip() + "\n\n" + sample.input
        else:
            prompt = sample.input

        enc = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        )
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        input_len = input_ids.size(1)

        with torch.no_grad():
            outputs = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                return_dict_in_generate=True,
            )

        seq = outputs.sequences[0]
        gen_ids = seq[input_len:]
        gen_text = tokenizer.decode(
            gen_ids, skip_special_tokens=True
        )

        pred_str = extract_first_int(gen_text)
        gold_str = sample.answer

        total += 1
        if pred_str is not None and pred_str == gold_str:
            correct += 1

        if idx < 3:
            print("====== 示例 ======")
            print(f"Q: {sample.input}")
            if use_context:
                print(
                    f"[包含 context，长度={len(sample.context.splitlines())} 行]"
                )
            print(f"生成: {gen_text!r}")
            print(f"预测: {pred_str}, 标准答案: {gold_str}")

    acc = correct / max(total, 1)
    print(
        f"评估结束：正确 {correct}/{total}，"
        f"准确率={acc:.4f}"
    )


if __name__ == "__main__":
    main()

