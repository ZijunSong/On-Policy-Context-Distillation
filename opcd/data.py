import json
import os
from dataclasses import dataclass
from typing import List


@dataclass
class Sample:
    input: str
    context: str
    answer: str


class JSONLinesDataset:
    """
    简单的 JSONL 数据集读取器。

    每一行应为带有字段:
        - input: 学生看到的输入 x
        - context: 需要被蒸馏的上下文 c
        - answer: 参考答案（字符串或数字，评估时使用）
    """

    def __init__(self, path: str):
        if not os.path.exists(path):
            raise FileNotFoundError(f"JSONL 数据文件不存在: {path}")
        self.samples: List[Sample] = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                input_text = obj.get("input")
                context = obj.get("context", "")
                answer = obj.get("answer", "")
                if input_text is None:
                    raise ValueError("JSONL 样本缺少必需字段 'input'")
                self.samples.append(
                    Sample(
                        input=input_text,
                        context=context,
                        answer=str(answer),
                    )
                )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Sample:
        return self.samples[idx]

