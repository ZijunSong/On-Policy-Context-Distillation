## 项目简介：On-Policy Context Distillation (OPCD) 复现

本仓库在 `OPCD` 目录下实现了论文 **On-Policy Context Distillation for Language Models**（Tianzhu Ye et al., 2026，简称 OPCD，[arxiv 链接](https://arxiv.org/pdf/2602.12275v1)）中的核心方法，用于：

- **将上下文中的“经验/系统提示”等知识蒸馏进模型参数**；
- 使用 **on-policy 采样 + 反向 KL 散度**，让学生模型在自己的生成轨迹上向带上下文的教师对齐；
- 支持一个简单的 **toy 数学推理实验**，可以完整跑通：
  - 基线（无上下文的学生）  
  - In-Context（带“经验”上下文的同一模型）  
  - OPCD 训练后的学生（不再需要上下文）

代码基于 PyTorch + HuggingFace Transformers 实现，重点在于 **方法流程的还原和可读性**，而不是追求与原文完全一致的模型规模和效果。

---

## 目录结构

```text
OPCD/
├── README.md                     # 本说明文档（中文）
├── requirements.txt              # Python 依赖
├── opcd/
│   ├── __init__.py
│   ├── opcd_trainer.py           # OPCD 训练核心逻辑（学生/教师 & 反向 KL）
│   ├── data.py                   # 数据集读取（JSONL: {input, context, answer}）
│   └── utils.py                  # 通用工具（设随机种子、日志等）
├── scripts/
│   ├── generate_toy_math_dataset.py  # 生成 toy 数学题 + 经验上下文 的 JSONL 数据
│   └── eval_toy_math.py              # 在 toy 数据上评估模型精度（有/无上下文）
└── train_opcd.py                 # 命令行训练脚本：在 (x, c) 上做 OPCD
```

你可以在此基础上很方便地替换为更大模型或其他数据集（例如 MedMCQA、TextArena 等），方法完全一致。

---

## 一、环境准备

### 1. Python 与 CUDA

- **Python 版本**：建议 `>=3.9`  
- **GPU**：建议使用支持 CUDA 的 NVIDIA GPU（至少 16GB 显存更为舒适）  
- **CUDA**：建议 `>=11.7`，保证与你安装的 `torch` 版本兼容。

如果你使用 Conda，可以这样创建环境（示例）：

```bash
conda create -n opcd python=3.10 -y
conda activate opcd
```

### 2. 安装依赖

在本项目根目录 `OPCD/` 下执行：

```bash
cd /home/test/test12/songzijun/OPCD
pip install -r requirements.txt
```

注意：

- `torch` 建议根据你的 CUDA 版本从 [PyTorch 官网](https://pytorch.org/) 或清华镜像选择合适的安装命令；
- 如你已经在全局或其他环境安装了较新的 `torch` / `transformers`，只要版本不低于 `requirements.txt` 中给出的下限即可。

**可选依赖**：当前 `requirements.txt` 仅包含运行 toy 实验（如 `gpt2`）所必需的 `torch` 与 `transformers`，避免在 CMake 较旧或无法编译 C++ 扩展的环境中安装失败。若你使用依赖 **sentencepiece** 的模型（如 LLaMA、Qwen 等），请单独执行 `pip install sentencepiece`（需本机可编译 C++ 或使用 conda 安装）；若使用 HuggingFace `datasets` 库读数据，可再安装 `pip install datasets`（会拉取 pyarrow，需 CMake ≥ 3.25 或使用预编译 wheel）。

---

## 二、数据准备（toy 数学 + 经验上下文）

原论文在 Experiential Knowledge Distillation 中用到了 DAPO-Math-17K、Frozen Lake、Sokoban 等数据集，本仓库提供了一个 **结构完全一致、但规模更小且易于复现** 的 toy 数学数据，用于快速验证方法。

### 1. 数据格式

训练与评估数据都采用 **JSON Lines（.jsonl）** 格式，每一行是一个 JSON 对象，基本字段为：

- **`input`**：学生在训练或推理时看到的输入 \(x\)，例如：“请计算：17 + 36 等于多少？只输出一个整数答案。”  
- **`context`**：我们希望被 **蒸馏** 进模型参数的“经验”或“系统提示” \(c\)。形式上可以参考原文的 “- EXPERIENCE ITEM: ...” 风格，例如：
  - `# Experience\n- EXPERIENCE ITEM: 计算整数加法时，可以逐位进位简化推理……`
- **`answer`**：该问题的标注答案（用于离线评估），例如 `53`。

示例一行（仅作说明）：

```json
{"input": "请计算：17 + 36 等于多少？只输出一个整数答案。", "context": "# Experience\n- EXPERIENCE ITEM: 当处理整数加法时，可以先分别计算十位和个位……", "answer": 53}
```

### 2. 生成 toy 数据集

我们提供脚本 `scripts/generate_toy_math_dataset.py` 来自动生成一批简单的整数加减法题，并附带固定风格的“经验”上下文。

在项目根目录执行：

```bash
python scripts/generate_toy_math_dataset.py \
  --train_path data/toy_math_train.jsonl \
  --eval_path data/toy_math_eval.jsonl \
  --num_train 2000 \
  --num_eval 200
```

脚本行为：

- 自动创建 `data/` 目录（如不存在）；  
- 随机生成简单的一元加减法题，范围例如 \([1, 100]\)；  
- 给每个样本附加一段固定的“经验”文本，风格与论文附录 A.5 中的 EXPERIENCE ITEM 类似；  
- 将训练集写入 `toy_math_train.jsonl`，评估集写入 `toy_math_eval.jsonl`。

你也可以根据自己的任务，参照上述 JSONL 格式自行构造 `(input, context, answer)` 数据集。

---

## 三、OPCD 训练：学生 & 教师 & 反向 KL

### 1. 模型选择

本实现使用 HuggingFace Transformers 的自回归语言模型接口（`AutoModelForCausalLM` + `AutoTokenizer`），你可以使用任何兼容 causal LM 的模型，例如：

- `gpt2` / `gpt2-medium` / `gpt2-xl`  
- 开源中文模型（需要能通过 Transformers 加载）  
- 或者你自己的本地 checkpoint 路径

在 OPCD 设置中，我们一般有两种配置：

- **Teacher-Student Distillation（推荐）**：  
  - `teacher_model`：能力更强 / 带上下文 `c` 的教师  
  - `student_model`：能力更弱 / 不带上下文的学生  
- **Self-Distillation**：  
  - 教师与学生模型权重相同，只是输入不同：  
    - 教师看到 `[c; x]`  
    - 学生只看到 `x`

本代码支持二者：如果你传入不同的 `--teacher_model_name_or_path` 与 `--student_model_name_or_path`，则是 teacher-student 设置；如果两者相同，则是 self-distillation。

### 2. OPCD 训练脚本接口

核心训练脚本为 `train_opcd.py`，主要参数如下（简化版）：

- **`--train_path`**：训练数据 JSONL 路径（字段需包含 `input` 与 `context`）  
- **`--student_model_name_or_path`**：学生模型名称或本地路径  
- **`--teacher_model_name_or_path`**：教师模型名称或本地路径（若不指定，则默认与学生相同，但会复制一份冻结为教师）  
- **`--output_dir`**：训练后学生模型的保存目录  
- **`--max_steps`**：训练步数（on-policy，每步重新采样学生输出 `y`）  
- **`--batch_size`**：每步抽样多少个样本（实现中逐样本计算损失，易读性优先）  
- **`--max_new_tokens`**：学生在每个样本上生成的最大新 token 数（即 \|y\| 上限）  
- **`--lr`**：学习率  
- **`--top_k`**：反向 KL 中保留的学生 `top-k` token 数（近似论文中的 top-k 计算）  

典型运行命令示例（使用 `gpt2` 自身做 self-distillation，在 toy 数学数据上做 200 步 OPCD）：

```bash
python train_opcd.py \
  --train_path data/toy_math_train.jsonl \
  --student_model_name_or_path gpt2 \
  --teacher_model_name_or_path gpt2 \
  --output_dir outputs/opcd_gpt2_toy_math \
  --max_steps 200 \
  --batch_size 2 \
  --max_new_tokens 32 \
  --lr 5e-6 \
  --top_k 128
```

训练过程中，脚本会周期性打印：

- 当前 step 的 **OPCD 反向 KL 损失**；  
- 训练耗时估计；  
- 自动将学生模型权重与 tokenizer 存入 `--output_dir`。

### 3. 算法实现细节（与原文对应）

在 `opcd/opcd_trainer.py` 中实现了一个简化版但结构对齐的 OPCD 训练流程：

1. **On-Policy 采样学生轨迹**  
   - 对于每个训练样本的输入 `x`，用当前学生模型 `π_θ(·|x)` 调用 `generate` 生成完整回复 `y`（不带上下文 `c`）；  
   - 这一步对应论文中“student model generates a response without the context”。
2. **构造教师与学生的前向输入**  
   - 学生前向：`[x; y_{<t}]`，预测 `y_t`；  
   - 教师前向：`[c; x; y_{<t}]`，预测同一个 `y_t`；  
   - 通过拼接 token 序列并截取最后 \|y\| 个位置的 logits，使两者在每个时间步 \(t\) 对齐。
3. **反向 KL（top-k 近似）**  
   - 对每个时间步 \(t\)，我们只保留学生分布中概率最高的 `top_k` 个 token 构成子词表 \(\mathcal{V}_{\text{top-k}}\)；  
   - 在该子集上计算：
     \[
     D_{KL}(\pi_\theta(\cdot|x, y_{<t}) \| \pi_{\text{teacher}}(\cdot|c, x, y_{<t}))
     \]
   - 并对一个样本内所有 \(t\) 平均，再对 batch 求平均，得到最终 loss。
4. **参数更新**  
   - 冻结教师模型参数，仅更新学生模型参数 \(\theta\)；  
   - 使用标准 AdamW 优化器，最小化上述 loss。

该流程与原文公式 (1)、(2) 以及 Algorithm 1 的思路一一对应，只是在工程实现上做了适度简化（例如逐样本计算、使用 HuggingFace 的 generate 接口等），方便理解与扩展。

---

## 四、评估与对比实验

为了复现类似于论文中 “Base / In-Context / Context Distill. / OPCD” 的对比，本仓库提供了一个简化的 toy 评估脚本 `scripts/eval_toy_math.py`。

### 1. 评估脚本接口

```bash
python scripts/eval_toy_math.py \
  --model_path <模型或 checkpoint 路径> \
  --dataset_path data/toy_math_eval.jsonl \
  --max_new_tokens 32 \
  --with_context false
```

主要参数：

- **`--model_path`**：任意可由 Transformers 加载的 causal LM 路径（如 `gpt2`、`outputs/opcd_gpt2_toy_math` 等）；  
- **`--dataset_path`**：评估数据 JSONL（需包含 `input`, `context`, `answer` 字段）；  
- **`--max_new_tokens`**：评估时生成的最大 token 数；  
- **`--with_context`**：布尔开关，决定是否在评估时将 `context` 也拼接进输入。

脚本会：

1. 逐条读取样本；  
2. 构造提示：
   - 若 `--with_context=false`：只用 `input` 作为模型输入；  
   - 若 `--with_context=true`：使用拼接后的 `[context]\n\n[input]` 作为输入；  
3. 调用模型 `generate` 生成答案文本，从中用简单规则/正则提取第一个整数；  
4. 与 `answer` 比较，统计准确率并打印。

### 2. 建议的对比流程

以 `gpt2` 为例，你可以复现一个最小版的 OPCD 对比实验：

1. **生成数据**

```bash
python scripts/generate_toy_math_dataset.py \
  --train_path data/toy_math_train.jsonl \
  --eval_path data/toy_math_eval.jsonl \
  --num_train 2000 \
  --num_eval 200
```

2. **评估 Base（无上下文）**

```bash
python scripts/eval_toy_math.py \
  --model_path gpt2 \
  --dataset_path data/toy_math_eval.jsonl \
  --max_new_tokens 32 \
  --with_context false
```

3. **评估 In-Context（带“经验”上下文）**

```bash
python scripts/eval_toy_math.py \
  --model_path gpt2 \
  --dataset_path data/toy_math_eval.jsonl \
  --max_new_tokens 32 \
  --with_context true
```

4. **进行 OPCD 训练（self-distillation 示例）**

```bash
python train_opcd.py \
  --train_path data/toy_math_train.jsonl \
  --student_model_name_or_path gpt2 \
  --teacher_model_name_or_path gpt2 \
  --output_dir outputs/opcd_gpt2_toy_math \
  --max_steps 200 \
  --batch_size 2 \
  --max_new_tokens 32 \
  --lr 5e-6 \
  --top_k 128
```

5. **评估 OPCD 蒸馏后的学生（不带上下文）**

```bash
python scripts/eval_toy_math.py \
  --model_path outputs/opcd_gpt2_toy_math \
  --dataset_path data/toy_math_eval.jsonl \
  --max_new_tokens 32 \
  --with_context false
```

你应当可以观察到类似于原文中趋势一致的现象：

- 带经验上下文的 In-Context 性能高于 Base；  
- 使用 OPCD 训练后的学生，在 **不再提供上下文** 的情况下，其性能可以向 In-Context 版本靠拢。

在有更强 GPU 资源和时间的前提下，你可以：

- 换成更大的中文/多语言模型；  
- 将 toy 数学数据替换为 DAPO-Math-17K 的子集或其他公开数学推理数据；  
- 为安全/医学等任务构造对应的系统 prompt `context`，复现论文第 4.2 节中的 System Prompt Distillation 实验思路。

---

## 五、进一步扩展建议

- **支持多轮对话或 TextArena 式文本游戏**：  
  - 将 `input` 扩展为多轮历史拼接；  
  - 将 `context` 设计为推理出的游戏规则或策略；  
  - 保持 OPCD 训练逻辑不变即可。
- **加入 off-policy Context Distillation baseline**：  
  - 固定一份教师生成的 `(c, x, y)` 数据集；  
  - 用 forward KL（学生在教师轨迹上最小化 KL）训练，形成与 OPCD 的直接对比。
- **与 RL 方法结合**：  
  - 在 OPCD 之后使用基于奖励的 PPO 等方法细调，观察对 OOD 能力和遗忘的影响。

---

如你希望在此基础上扩展到具体科研项目（例如复现论文中所有表格结果、接入大规模 RL 系统等），我也可以在后续对代码进行结构升级（例如配置系统、分布式训练、日志与可视化等）。接下来我将在 `opcd/` 与 `scripts/` 中填充具体实现代码。

