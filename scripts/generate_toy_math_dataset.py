import argparse
import json
import os
import random
from typing import Tuple


EXPERIENCE_TEXT = """# Experience
- EXPERIENCE ITEM: 处理整数加减法时，可以优先分解为十位和个位分别运算，再合并结果，以减少心算负担。
- EXPERIENCE ITEM: 当出现减法且被减数小于减数时，可以先交换顺序计算较大的减较小的，并在推理中明确说明需要取相反数或考虑符号。
- EXPERIENCE ITEM: 在解答数学题时，先用自然语言复述题意，再写出对应的算式，有助于减少因为误读题目导致的失误。
"""


def gen_add_or_sub() -> Tuple[str, int]:
    a = random.randint(1, 100)
    b = random.randint(1, 100)
    op = random.choice(["+", "-"])
    if op == "+":
        question = f"请计算：{a} + {b} 等于多少？只输出一个整数答案。"
        answer = a + b
    else:
        # 为了简单，这里允许出现负数结果
        question = f"请计算：{a} - {b} 等于多少？只输出一个整数答案，可以为负数。"
        answer = a - b
    return question, answer


def write_jsonl(path: str, num_samples: int) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for _ in range(num_samples):
            q, ans = gen_add_or_sub()
            obj = {
                "input": q,
                "context": EXPERIENCE_TEXT,
                "answer": ans,
            }
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="生成 toy 数学 + 经验上下文 的 JSONL 数据集"
    )
    parser.add_argument(
        "--train_path",
        type=str,
        default="data/toy_math_train.jsonl",
        help="训练集输出路径",
    )
    parser.add_argument(
        "--eval_path",
        type=str,
        default="data/toy_math_eval.jsonl",
        help="评估集输出路径",
    )
    parser.add_argument(
        "--num_train",
        type=int,
        default=2000,
        help="训练样本数量",
    )
    parser.add_argument(
        "--num_eval",
        type=int,
        default=200,
        help="评估样本数量",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1234,
        help="随机种子",
    )

    args = parser.parse_args()
    random.seed(args.seed)

    print(
        f"生成训练数据 {args.num_train} 条到 {args.train_path}，"
        f"评估数据 {args.num_eval} 条到 {args.eval_path}"
    )
    write_jsonl(args.train_path, args.num_train)
    write_jsonl(args.eval_path, args.num_eval)
    print("完成。")


if __name__ == "__main__":
    main()

