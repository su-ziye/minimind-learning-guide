# MiniMind 七天上手指南：从零训练一个小参数 LLM

> 基于 [jingyaogong/minimind](https://github.com/jingyaogong/minimind)  
> 53k+ Stars | Apache 2.0 | Python

---

## 项目简介

MiniMind 是一个极简但完整的 LLM（大语言模型）训练项目。它的核心目标：**让每个人都能从零开始训练一个自己的小模型，并且理解 LLM 的每一行代码。**

- 最小的模型仅 **26M** 参数，完整版也只需要 **64M** 参数
- 单卡 NVIDIA 3090 下，**2 小时** 即可完成预训练
- 覆盖 LLM **全流程**：Pretrain → SFT → LoRA → RLHF (DPO/PPO/GRPO) → Tool Use → Agentic RL
- **无需依赖 HuggingFace transformers**：核心代码全部从零用 PyTorch 实现
- 支持中文和英文

---

## 学前准备

### 硬件要求

| 环境 | 最低配置 |
|------|---------|
| CPU | Intel i5/i7 即可 |
| RAM | 16 GB+ |
| GPU | NVIDIA GeForce RTX 3090（24GB）× 1（训练） |
| 磁盘 | 20 GB 以上空闲空间 |

> 没有 GPU 也完全可以学习代码和理解原理，只是训练步骤会很慢。云 GPU（如 AutoDL）也是好选择。

### 前置知识

| 知识点 | 需要程度 | 说明 |
|--------|---------|------|
| Python 基础 | 必须 | 能读懂 Python 代码、会用 pip |
| PyTorch 基础 | 推荐 | 了解 Tensor、nn.Module、自动求导 |
| Transformer 概念 | 了解即可 | 知道 Self-Attention 是什么，边学边补 |
| 深度学习基础 | 了解即可 | 知道什么是损失函数、梯度下降 |
| Linux 命令行 | 了解即可 | 会 cd、ls、pip install 就行 |

### 环境搭建

```bash
# 1. 克隆仓库（depth=1 只取最新版本，节省空间）
git clone --depth 1 https://github.com/jingyaogong/minimind
cd minimind

# 2. 安装依赖
pip install -r requirements.txt

# 3. 验证 CUDA 是否可用
python -c "import torch; print(torch.cuda.is_available())"
```

> 建议使用 conda 或 venv 创建独立虚拟环境，避免依赖冲突。

---

## 项目结构一览

```
minimind/
├── model/                     # 模型定义
│   ├── model_minimind.py      #   核心模型（Transformer 架构）
│   ├── model_lora.py          #   LoRA 微调模型
│   └── tokenizer_config.json  #   分词器配置
│
├── trainer/                   # 训练脚本（每种一个文件）
│   ├── train_pretrain.py      #   预训练（Pretrain）
│   ├── train_full_sft.py      #   全量监督微调（SFT）
│   ├── train_lora.py          #   LoRA 微调
│   ├── train_dpo.py           #   DPO 偏好对齐
│   ├── train_ppo.py           #   PPO 强化学习对齐
│   ├── train_grpo.py          #   GRPO 群组相对策略优化
│   ├── train_agent.py         #   Agentic RL（工具调用）
│   ├── train_distillation.py  #   知识蒸馏
│   ├── train_tokenizer.py     #   训练分词器
│   └── trainer_utils.py       #   训练工具函数
│
├── dataset/                   # 数据集处理
│   ├── lm_dataset.py          #   通用数据加载器
│   └── dataset.md             #   数据集说明
│
├── scripts/                   # 实用脚本
│   ├── web_demo.py            #   Streamlit 对话界面
│   ├── serve_openai_api.py    #   OpenAI 兼容 API 服务
│   ├── chat_api.py            #   API 测试客户端
│   ├── convert_model.py       #   模型格式转换
│   └── eval_toolcall.py       #   工具调用评测
│
├── eval_llm.py                # 模型推理评测
└── requirements.txt           # 依赖清单
```

---

# 七日学习计划

> 每天约 2-3 小时的学习 + 实践时间。重点是：看懂代码 + 亲自运行。

---

## 第 1 天：走进 LLM 的世界

**目标**：理解 LLM 是什么，跑通第一个推理 demo。

### 1.1 基础知识（30 分钟）

阅读以下概念（维基百科 / 科普文章即可，不需要深入）：

- **LLM（大语言模型）** 是什么：一个根据上文预测下一个 token 的概率模型
- **Token（词元）** 是什么：文本被切分后的最小单位（如 "hello" → ["hel", "lo"]）
- **Transformer** 的三个核心部件：Self-Attention、FFN、LayerNorm
- **训练 vs 推理** 的区别

### 1.2 动手：下载模型并推理（60 分钟）

```bash
# 下载预训练好的 MiniMind-3 模型（64M 参数）
# 方式一：从 ModelScope
modelscope download --model gongjy/minimind-3 --local_dir ./minimind-3

# 方式二：从 HuggingFace
git clone https://huggingface.co/jingyaogong/minimind-3
```

```bash
# 运行推理——和你的第一个小 LLM 对话！
python eval_llm.py --load_from ./minimind-3
```

输入一些问题试试：
- "你好，请介绍一下自己"
- "世界上最高的山是什么？"
- "用 Python 写一个快速排序"

### 1.3 阅读代码：eval_llm.py（30 分钟）

打开 `eval_llm.py`，带着以下问题阅读：
1. 模型是怎么加载的？
2. 用户输入是怎么被处理的？
3. 模型是怎么一个字一个字生成回答的？（自回归生成）
4. `temperature` 和 `top_p` 参数是干什么的？

### 第 1 天检查清单
- [ ] 理解了 LLM 的核心概念（token、transformer、自回归）
- [ ] 成功运行 `eval_llm.py`，和模型完成对话
- [ ] 能解释 `eval_llm.py` 的推理流程

---

## 第 2 天：深入模型的"心脏"——Transformer 架构

**目标**：读懂 MiniMind 的模型定义代码，理解 Transformer 的每一层。

### 2.1 学习核心代码（90 分钟）

打开 `model/model_minimind.py`，逐层理解：

```
MiniMindForCausalLM (顶层)
 └── MiniMindModel (模型主体)
      ├── Embedding 层         → 把 token ID 变成向量
      ├── N × MiniMindBlock    → Transformer 的核心模块
      │    ├── RMSNorm         → 归一化
      │    ├── Attention       → 自注意力（Q, K, V）
      │    └── FeedForward     → 前馈网络（SwiGLU）
      └── RMSNorm + lm_head    → 输出层，预测下一个 token
```

**重点理解的问题：**

1. **Embedding** 做什么？为什么 token ID 需要变成向量？
2. **Self-Attention** 的 Q、K、V 分别是什么含义？
3. **Multi-Head Attention** 为什么要有多个头？每个头在做什么？
4. **RoPE（旋转位置编码）** 是怎么把位置信息编码进去的？
5. **SwiGLU** 激活函数和普通 ReLU 有什么区别？
6. **RMSNorm** 和 LayerNorm 的区别？

### 2.2 动手实践（30 分钟）

```bash
# 用 Python 交互式探索模型
python -c "
import torch
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

# 创建一个小模型
config = MiniMindConfig(
    hidden_size=512,        # 隐藏层维度
    num_hidden_layers=6,    # 层数
    num_attention_heads=8,  # 注意力头数
    vocab_size=6400,        # 词表大小
)
model = MiniMindForCausalLM(config)

# 打印模型结构和参数量
print(f'参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M')

# 创建一个随机输入，看看模型输出什么
x = torch.randint(0, 6400, (1, 16))  # batch=1, seq_len=16
output = model(x)
print(f'输出形状: {output.logits.shape}')  # 应该是 (1, 16, 6400)
"
```

### 2.3 扩展阅读

- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)（强烈推荐！图解 Transformer）
- 跟读 `trainer/train_pretrain.py` 的前 50 行，了解训练入口

### 第 2 天检查清单
- [ ] 能画出 MiniMind 模型的层级结构图
- [ ] 理解了 Attention 的 Q/K/V 计算流程
- [ ] 知道 RoPE 是如何编码位置信息的
- [ ] 在 Python 中成功创建并运行了一个 MiniMind 模型实例

---

## 第 3 天：分词器——LLM 的"词典"

**目标**：理解分词原理，亲手训练一个分词器。

### 3.1 分词基础（30 分钟）

Token 是 LLM 的最小处理单位。你需要理解：

- **BPE（Byte Pair Encoding）**：最常用的分词算法
  - 原理：从字符开始，反复合并最高频的字符对
  - 最终得到一系列 subword（子词）
- **词表（Vocabulary）**：所有 token 的集合，通常几千到几十万
- **特殊 Token**：`<|im_start|>`、`<|im_end|>`、`<pad>` 等

### 3.2 阅读代码（30 分钟）

打开 `trainer/train_tokenizer.py`，理解：
1. 训练数据是怎么准备的？
2. BPE 训练的核心参数（vocab_size、min_frequency 等）
3. 分词器训练完成后，如何保存和加载？

### 3.3 动手实践（60 分钟）

```bash
# 训练一个自己的分词器
# 先准备一个文本语料（比如把一些中文文章放在一个 txt 文件里）
echo "这是一段测试文本。MiniMind 是一个很棒的项目。" > ./corpus.txt

# 运行分词器训练脚本
python trainer/train_tokenizer.py
```

然后探索训练好的分词器：

```python
from transformers import AutoTokenizer

# 加载自己训练的 tokenizer
tokenizer = AutoTokenizer.from_pretrained("./model")

# 测试分词
text = "你好，MiniMind！"
tokens = tokenizer.tokenize(text)
print(f"原始文本: {text}")
print(f"分词结果: {tokens}")
print(f"Token IDs: {tokenizer.encode(text)}")
print(f"词表大小: {tokenizer.vocab_size}")

# 试试中英文混合
text2 = "今天天气真好，I love coding!"
print(tokenizer.tokenize(text2))
```

### 第 3 天检查清单
- [ ] 理解 BPE 分词算法的基本原理
- [ ] 知道特殊 token 的作用
- [ ] 成功训练或加载了一个分词器
- [ ] 能解释为什么同一个中文词可能被切成不同的 token 数量

---

## 第 4 天：预训练（Pretrain）——模型"学说话"的第一步

**目标**：理解并运行预训练流程，这是 LLM 训练的根基。

### 4.1 预训练概念（30 分钟）

预训练（Pretraining）是 LLM 训练中最基础、最耗时的阶段。核心任务很简单：**给定前文，预测下一个 token**。

- 训练数据：海量无标注文本（几 GB 到几 TB）
- 训练目标：Next Token Prediction 的交叉熵损失最小化
- 产物：Base Model（基座模型），此时模型只是一个"补全机器"，还没有对话能力

### 4.2 阅读训练代码（60 分钟）

打开 `trainer/train_pretrain.py`，逐段理解：

```
训练循环结构：
1. 加载数据（dataset）
2. 构建模型（model）
3. 设置优化器（AdamW）和学习率调度器（Cosine）
4. 训练循环：
   for epoch in range(num_epochs):
       for batch in dataloader:
           input_ids = batch   # 输入 token 序列
           labels = batch      # 标签就是输入本身（自监督）
           outputs = model(input_ids)
           loss = CrossEntropy(outputs, labels)
           loss.backward()
           optimizer.step()
5. 保存 checkpoint
```

**重点问题：**
1. 为什么预训练的 labels 就是 input_ids 本身？（自监督学习）
2. `ignore_index` 参数有什么用？（忽略 padding token）
3. 学习率 warmup 是做什么的？
4. gradient accumulation 是什么，为什么需要它？

### 4.3 动手实践（30 分钟）

```bash
# 下载预训练数据，然后直接运行
python trainer/train_pretrain.py
```

如果 GPU 显存不够，可以调整 `config` 中的参数：
```python
# 减小 batch size 和序列长度
batch_size = 8        # 默认可能是 32
seq_len = 256         # 默认可能是 512
```

训练过程中观察 loss 曲线：
- 正常情况：loss 持续下降，从 10+ 降到 3-5 左右
- 不正常：loss 不降或震荡 → 检查学习率、数据质量

### 第 4 天检查清单
- [ ] 理解预训练的目标和流程
- [ ] 能解释自监督学习在 LLM 中的运作方式
- [ ] 成功启动了预训练（即使只跑几个 step）
- [ ] 理解了 loss 变化意味着什么

---

## 第 5 天：监督微调（SFT）和 LoRA

**目标**：让模型从"文字补全器"变成"对话助手"。

### 5.1 SFT 概念（30 分钟）

预训练后的模型只会补全文本，无法对话。SFT（Supervised Fine-Tuning）教会模型对话模式。

**数据格式**对比：

```
Pretrain 数据：
"今天天气真好，阳光明媚，我决定去公园散步..."

SFT 数据（对话格式）：
<|im_start|>user
你好，请介绍一下深度学习<|im_end|>
<|im_start|>assistant
深度学习是机器学习的一个分支，它使用多层神经网络...
<|im_end|>
```

### 5.2 LoRA 概念（20 分钟）

全量微调（Full SFT）需要更新所有参数，很耗显存。LoRA（Low-Rank Adaptation）是一种高效的微调方法：

- 在原有权重旁加一个"小矩阵"（低秩分解）
- 只训练这个小的适配矩阵
- 可以节省 90%+ 的显存

### 5.3 阅读代码（40 分钟）

分别阅读：
1. `trainer/train_full_sft.py` — 全量 SFT
2. `trainer/train_lora.py` — LoRA 微调
3. `model/model_lora.py` — LoRA 模型定义

理解 LoRA 的核心实现：
- 如何注入 adapter（在 Attention 的 Q、V 矩阵后插入低秩矩阵）
- merge/unmerge 是如何工作的

### 5.4 动手实践（30 分钟）

```bash
# 全量 SFT（如果有足够显存）
python trainer/train_full_sft.py

# LoRA 微调（更推荐，显存友好）
python trainer/train_lora.py
```

训练后，用微调好的模型对话：
```bash
python eval_llm.py --load_from ./out --weight lora
```

对比微调前后的区别：
- 微调前：模型只会续写，不会对话
- 微调后：模型能回应用户的问题

### 第 5 天检查清单
- [ ] 理解 SFT 的对话数据格式
- [ ] 理解 LoRA 的原理和优势
- [ ] 成功运行了 SFT 或 LoRA 训练
- [ ] 体验了微调前后模型行为的变化

---

## 第 6 天：对齐训练（RLHF/DPO/PPO/GRPO）

**目标**：理解如何让模型的输出更符合人类偏好。

### 6.1 为什么需要对齐（20 分钟）

SFT 后的模型能对话了，但可能：
- 生成有害内容
- 回答冗长啰嗦
- 编造事实

对齐（Alignment）就是用人类偏好来约束模型行为。

### 6.2 四种对齐方法（40 分钟）

MiniMind 实现了四种对齐方法，每种都有对应训练脚本：

| 方法 | 文件 | 核心思想 |
|------|------|---------|
| **DPO** | `train_dpo.py` | 直接拿"好回答 vs 差回答"对比学习，不需要 reward model |
| **PPO** | `train_ppo.py` | 经典 RLHF 流程：reward model → PPO 优化 |
| **GRPO** | `train_grpo.py` | 群组采样，组内对比，无需 reward model |
| **CISPO** | `train_ppo.py` 内 | PPO 的变体，加入一致性约束 |

**推荐学习顺序**：先看 DPO（最简单），再看 GRPO（更高效），最后看 PPO（经典流程）。

### 6.3 动手实践（30 分钟）

```bash
# DPO 训练（推荐新手先跑这个）
python trainer/train_dpo.py
```

关键概念：
- **chosen vs rejected**：同一个 prompt，人类的优选回答 vs 差评回答
- **reference model**：DPO 需要一个冻结的参考模型来防止跑偏

```bash
# GRPO 训练
python trainer/train_grpo.py
```

GRPO 的巧妙之处：对同一个 prompt 生成多个回答（一个 group），然后在组内比较，好的加分差的减分。

### 6.4 扩展理解（30 分钟）

阅读 `trainer/train_agent.py`，理解 Agentic RL：
- 模型不仅生成文本，还能调用工具（tool calling）
- 训练数据包含 `<tool_call>` 和 `<tool_response>` 标记
- 通过强化学习优化工具调用策略

### 第 6 天检查清单
- [ ] 理解 RLHF 的动机和基本流程
- [ ] 能区分 DPO / PPO / GRPO 的异同
- [ ] 成功运行了至少一种对齐训练
- [ ] 理解了 Tool Calling 的训练方式

---

## 第 7 天：部署与总结

**目标**：把训练的模型部署成 API 服务，回顾整个学习旅程。

### 7.1 部署 API 服务（30 分钟）

```bash
# 启动 OpenAI 兼容的 API 服务
cd scripts
python serve_openai_api.py
```

这会在 `http://localhost:8998` 启动服务，提供标准 OpenAI API 格式：

```bash
# 测试 API
curl http://localhost:8998/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "minimind",
    "messages": [{"role": "user", "content": "用 Python 写一个冒泡排序"}],
    "temperature": 0.7,
    "max_tokens": 1024
  }'
```

### 7.2 搭建 Web 聊天界面（20 分钟）

```bash
# 安装 Streamlit
pip install streamlit

# 启动 Web 界面
cd scripts
streamlit run web_demo.py
```

浏览器打开 `http://localhost:8501`，就能像 ChatGPT 一样和你的模型聊天了。

### 7.3 用第三方工具推理（30 分钟）

尝试用 Ollama 或 llama.cpp 加载你的模型：

```bash
# Ollama
ollama run jingyaogong/minimind-3

# vLLM（高性能推理）
vllm serve /path/to/model --model-impl transformers --served-model-name "minimind" --port 8998
```

### 7.4 完整训练流程串联（30 分钟）

回顾你 7 天走过的路，MiniMind 的完整训练流程：

```
                    数据预处理
                        ↓
               ┌──→ 训练 Tokenizer
               │
               ↓
           预训练 (Pretrain)
               ↓
        ┌──────┼──────┐
        ↓      ↓      ↓
   Full SFT  LoRA   Distillation
        ↓      ↓
   ┌────┼──────┼──────┐
   ↓    ↓      ↓      ↓
  DPO  PPO   GRPO  Agentic RL
        ↓
   评估 (Benchmark)
        ↓
   部署 (API / Web)
```

### 7.5 总结和进阶方向

你现在已经掌握了：

| 技能 | 程度 |
|------|------|
| 理解 Transformer 架构 | 能读懂和修改模型代码 |
| 分词器原理与训练 | 能训练自定义 BPE 分词器 |
| 预训练流程 | 能独立启动预训练任务 |
| SFT / LoRA 微调 | 能微调模型适应特定任务 |
| RLHF 对齐 | 理解 DPO/PPO/GRPO 的工作原理 |
| 模型部署 | 能部署 API 和 Web 服务 |

**进阶学习方向：**
1. 尝试用不同数据训练一个领域专用模型（如医学、法律）
2. 学习多模态模型（MiniMind-V），给模型加上"眼睛"
3. 学习推理加速（量化、KV Cache、Flash Attention）
4. 参与 MiniMind 社区，提交 Issue/PR

---

## 附录

### A. 常见问题

**Q: 没有 GPU 能学吗？**
A: 完全可以！CPU 也能跑推理。训练时间会很长，但学习代码和理解流程不需要 GPU。

**Q: 7 天学不完怎么办？**
A: 每个人的节奏不同。关键是把每天的代码读懂、跑通，比赶进度更重要。

**Q: 遇到 bug 怎么办？**
A: 先去 [GitHub Issues](https://github.com/jingyaogong/minimind/issues) 搜索，大概率有人遇到过同样的问题。

### B. 推荐资源

| 资源 | 链接 | 说明 |
|------|------|------|
| 官方文档 | https://github.com/jingyaogong/minimind | 最权威的参考 |
| 视频教程 | https://www.bilibili.com/video/BV12dHPeqE72 | 作者录制的讲解视频 |
| ModelScope 在线体验 | https://www.modelscope.cn/studios/gongjy/MiniMind | 无需本地部署 |
| The Illustrated Transformer | https://jalammar.github.io/illustrated-transformer/ | 图解 Transformer |
| Andrej Karpathy - Let's build GPT | https://www.youtube.com/watch?v=kCc8FmEb1nY | GPT 从零实现 |
| 跟李沐学 AI | https://space.bilibili.com/1567748478 | 深度学习论文精读 |

### C. 模型变体速查

| 模型 | 参数量 | 适用场景 |
|------|--------|---------|
| minimind-3 | 64M | 主力模型，性能最好 |
| minimind-3-moe | 198M-A64M | MoE 版本，推理效率高 |
| minimind2-small | 26M | 极度轻量，CPU 可跑 |
| minimind-v1 | 108M | 第一代完整版 |

---

> 祝你学习顺利！LLM 并不神秘，7 天足够你揭开它的面纱。
