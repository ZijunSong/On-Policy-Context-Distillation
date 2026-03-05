import logging
import os
import random
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def init_logging() -> None:
    logging.basicConfig(
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        level=logging.INFO,
    )


@dataclass
class OPCDConfig:
    train_path: str
    student_model_name_or_path: str
    teacher_model_name_or_path: Optional[str]
    output_dir: str

    max_steps: int = 200
    batch_size: int = 2
    max_new_tokens: int = 32
    lr: float = 5e-6
    weight_decay: float = 0.0
    warmup_steps: int = 0
    logging_steps: int = 10

    top_k: int = 128
    max_input_length: int = 512
    max_context_length: int = 1024

    seed: int = 42

    def ensure_output_dir(self) -> None:
        os.makedirs(self.output_dir, exist_ok=True)

