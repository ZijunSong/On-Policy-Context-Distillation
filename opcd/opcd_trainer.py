import logging
import os
import random
from typing import Optional

import torch
from torch.optim import AdamW
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from .data import JSONLinesDataset, Sample
from .utils import OPCDConfig, get_device


logger = logging.getLogger(__name__)


class OPCDTrainer:
    """
    一个与论文结构对齐的简化版 OPCD 训练器。

    关键点：
    - on-policy：每一步都用当前学生模型在 x 上生成 y 作为训练轨迹；
    - 教师看到 [c; x; y_{<t}]，学生看到 [x; y_{<t}]；
    - 通过 top-k 近似在学生分布支持上计算反向 KL D_KL(p_student || p_teacher)。

    注意：当前实现假定教师与学生共享同一 tokenizer / 词表，
    因此在 teacher-student 设置中推荐使用同一系列模型。
    """

    def __init__(self, config: OPCDConfig):
        self.config = config
        self.device = get_device()

        logger.info("加载数据集: %s", config.train_path)
        self.dataset = JSONLinesDataset(config.train_path)

        logger.info("加载学生模型: %s", config.student_model_name_or_path)
        self.tokenizer = AutoTokenizer.from_pretrained(
            config.student_model_name_or_path
        )
        if self.tokenizer.pad_token is None:
            # 对于 GPT2 等模型，默认没有 pad_token，这里将 eos 作为 pad 使用
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        self.student = AutoModelForCausalLM.from_pretrained(
            config.student_model_name_or_path
        ).to(self.device)

        teacher_path: str = (
            config.teacher_model_name_or_path
            if config.teacher_model_name_or_path is not None
            else config.student_model_name_or_path
        )
        logger.info("加载教师模型: %s", teacher_path)
        self.teacher = AutoModelForCausalLM.from_pretrained(teacher_path).to(
            self.device
        )
        for p in self.teacher.parameters():
            p.requires_grad = False
        self.teacher.eval()

        self.optimizer = AdamW(
            self.student.parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay,
        )
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=config.warmup_steps,
            num_training_steps=config.max_steps,
        )

        vocab_size = self.student.config.vocab_size
        if config.top_k > vocab_size:
            logger.warning(
                "top_k=%d 大于词表大小 %d，自动截断为 %d",
                config.top_k,
                vocab_size,
                vocab_size,
            )
            self.config.top_k = vocab_size

    def _sample_batch(self) -> list[Sample]:
        return [
            self.dataset[random.randrange(len(self.dataset))]
            for _ in range(self.config.batch_size)
        ]

    def _encode_text(
        self, text: str, max_length: int
    ) -> torch.Tensor:
        encoded = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
        )
        return encoded["input_ids"][0].to(self.device)

    def _compute_sample_loss(self, sample: Sample) -> Optional[torch.Tensor]:
        """
        对单个样本 (x, c) 计算 OPCD 反向 KL 损失。

        返回：
            标量 loss 张量；如生成长度过短则返回 None。
        """
        # 1) 学生在 x 上进行 on-policy 生成，得到 y
        x_ids = self._encode_text(
            sample.input, self.config.max_input_length
        )

        with torch.no_grad():
            gen_outputs = self.student.generate(
                input_ids=x_ids.unsqueeze(0),
                attention_mask=torch.ones_like(x_ids.unsqueeze(0)),
                max_new_tokens=self.config.max_new_tokens,
                do_sample=True,
                top_p=0.95,
                temperature=1.0,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                return_dict_in_generate=True,
                output_scores=False,
            )

        full_seq = gen_outputs.sequences[0]  # [len_x + len_y]
        len_x = x_ids.size(0)
        if full_seq.size(0) <= len_x:
            # 没有真正生成新 token，跳过该样本
            return None
        y_ids = full_seq[len_x:]  # 只包含生成部分 y
        if y_ids.size(0) < 1:
            return None

        # 2) 构造学生与教师的前向输入
        # 学生： [x; y_{<t}]
        student_input_ids = torch.cat(
            [x_ids, y_ids[:-1]],
            dim=0,
        ).unsqueeze(0)
        student_attn_mask = torch.ones_like(student_input_ids)

        # 教师： [c; x; y_{<t}]
        context_text = sample.context or ""
        if context_text.strip():
            c_ids = self._encode_text(
                context_text, self.config.max_context_length
            )
            teacher_input_ids = torch.cat(
                [c_ids, x_ids, y_ids[:-1]],
                dim=0,
            ).unsqueeze(0)
        else:
            teacher_input_ids = torch.cat(
                [x_ids, y_ids[:-1]],
                dim=0,
            ).unsqueeze(0)
        teacher_attn_mask = torch.ones_like(teacher_input_ids)

        # 3) 前向计算 logits，并截取对应 y 的位置
        self.student.train()
        student_outputs = self.student(
            input_ids=student_input_ids,
            attention_mask=student_attn_mask,
        )

        with torch.no_grad():
            teacher_outputs = self.teacher(
                input_ids=teacher_input_ids,
                attention_mask=teacher_attn_mask,
            )

        y_len = y_ids.size(0)
        student_logits_y = student_outputs.logits[:, -y_len:, :]
        teacher_logits_y = teacher_outputs.logits[:, -y_len:, :]

        # 4) 在学生分布的 top-k 支持上计算反向 KL
        # 形状：(y_len, vocab)
        student_logits_y = student_logits_y.squeeze(0)
        teacher_logits_y = teacher_logits_y.squeeze(0)

        log_probs_student = torch.log_softmax(
            student_logits_y, dim=-1
        )
        log_probs_teacher = torch.log_softmax(
            teacher_logits_y, dim=-1
        )
        probs_student = torch.exp(log_probs_student)

        k = min(self.config.top_k, probs_student.size(-1))
        probs_s_topk, topk_indices = torch.topk(
            probs_student, k=k, dim=-1
        )
        log_p_s_topk = torch.gather(
            log_probs_student, dim=-1, index=topk_indices
        )
        log_p_t_topk = torch.gather(
            log_probs_teacher, dim=-1, index=topk_indices
        )

        # D_KL(p_s || p_t) = sum p_s (log p_s - log p_t)
        kl_per_token = (
            probs_s_topk * (log_p_s_topk - log_p_t_topk)
        ).sum(dim=-1)
        loss = kl_per_token.mean()
        return loss

    def train(self) -> None:
        logger.info(
            "开始 OPCD 训练，样本数=%d，max_steps=%d，batch_size=%d",
            len(self.dataset),
            self.config.max_steps,
            self.config.batch_size,
        )

        os.makedirs(self.config.output_dir, exist_ok=True)

        global_step = 0
        running_loss = 0.0
        while global_step < self.config.max_steps:
            batch = self._sample_batch()
            self.optimizer.zero_grad()

            batch_loss_sum = 0.0
            effective_samples = 0

            for sample in batch:
                loss = self._compute_sample_loss(sample)
                if loss is None:
                    continue
                # 归一化到 batch 维度，避免 batch_size 变化影响梯度尺度
                (loss / self.config.batch_size).backward()
                batch_loss_sum += loss.item()
                effective_samples += 1

            if effective_samples == 0:
                logger.warning(
                    "当前 batch 全部样本生成长度过短，跳过该步"
                )
                continue

            torch.nn.utils.clip_grad_norm_(
                self.student.parameters(), max_norm=1.0
            )
            self.optimizer.step()
            self.scheduler.step()

            global_step += 1
            avg_loss = batch_loss_sum / max(
                effective_samples, 1
            )
            running_loss += avg_loss

            if global_step % self.config.logging_steps == 0:
                mean_loss = running_loss / self.config.logging_steps
                logger.info(
                    "step %d | avg OPCD loss over last %d steps: %.4f",
                    global_step,
                    self.config.logging_steps,
                    mean_loss,
                )
                running_loss = 0.0

        logger.info("训练完成，保存模型到: %s", self.config.output_dir)
        self.student.save_pretrained(self.config.output_dir)
        self.tokenizer.save_pretrained(self.config.output_dir)

