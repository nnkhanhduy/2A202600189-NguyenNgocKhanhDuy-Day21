# Lab 21 - Evaluation Report

**Hoc vien**: Nguyễn Ngọc Khánh Duy - 2A202600189  
**Ngay nop**: 2026-05-07  
**Submission option**: B - GitHub + HuggingFace Hub

## 1. Setup

- **Base model**: `unsloth/Qwen2.5-3B-bnb-4bit`
- **Fine-tuning method**: QLoRA 4-bit + LoRA adapters
- **Dataset**: `5CD-AI/Vietnamese-alpaca-gpt4-gg-translated`
- **Dataset size used**: 200 samples, split 90/10 into about 180 train samples and 20 eval samples
- **Data format**: Alpaca-style instruction data with `instruction`, `input`, and `output`
- **Token length analysis**: p50 = 227, p95 = 562, p99 = 704
- **max_seq_length**: 1024, selected from p95 and capped at 1024 for T4 mode
- **GPU**: Tesla T4, max memory about 14.563 GB
- **LoRA target modules**: `q_proj`, `v_proj`
- **LoRA dropout**: 0
- **Effective batch size**: 8
- **Training cost**: about $0.07, based on 12.1 training minutes at $0.35/hour
- **HuggingFace adapter link**: https://huggingface.co/nguyenduy2714/lab21-qwen25-3b-r16

I chose Qwen2.5-3B because it is a compact multilingual model that fits well on a free Colab T4 GPU. The Vietnamese Alpaca dataset was suitable for this lab because it already contains instruction-following examples in Vietnamese, making it a good match for testing LoRA rank trade-offs.

## 2. Rank Experiment Results

| Rank | Alpha | Trainable Params | Train Time | Peak VRAM | Eval Loss | Perplexity |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 16 | 1,843,200 | 3.92 min | 7.22 GB | 1.5577 | 4.7479 |
| 16 | 32 | 3,686,400 | 4.32 min | 6.62 GB | 1.5161 | 4.5544 |
| 64 | 128 | 14,745,600 | 3.90 min | 8.00 GB | 1.4768 | 4.3790 |

The results show that increasing LoRA rank improved eval loss and perplexity. Rank 64 achieved the best perplexity, but it also used the most trainable parameters and the highest peak VRAM. Rank 16 gave a strong middle point: it improved over rank 8 while using far fewer parameters than rank 64. Rank 8 was the lightest adapter, but its perplexity was the worst among the three.

## 3. Loss Curve Analysis

The notebook was run in T4 mode, so evaluation during training was disabled to reduce VRAM usage. Because of that, the loss curve mainly shows training loss, while eval loss was computed after training each adapter.

The final evaluation results do not show a severe overfitting signal. Perplexity improved as rank increased: r8 = 4.7479, r16 = 4.5544, and r64 = 4.3790. This suggests that the model benefited from extra adapter capacity on this dataset. However, since the dataset only used 200 samples, I would still be careful about choosing r64 for production without a larger validation set. A higher rank can memorize small datasets more easily, even if it gives better eval loss on a small eval split.

The saved loss curve is included as `result/loss curve.png`.

## 4. Qualitative Comparison

### Example 1

**Prompt**: Giai thich khai niem machine learning cho nguoi moi bat dau.

**Base**: The base model gave a generally correct explanation, but the answer was long and somewhat repetitive.

**Fine-tuned r16**: The fine-tuned model explained machine learning as part of AI and connected it to learning from data and making predictions.

**Comment**: Improved. The fine-tuned answer was more direct and closer to an instruction-answering style.

### Example 2

**Prompt**: Viet doan code Python tinh so Fibonacci thu n.

**Base**: The base model started a recursive-style solution, but the output was cut off.

**Fine-tuned r16**: The fine-tuned model started a cleaner iterative solution with checks for negative input, `n == 0`, and `n == 1`.

**Comment**: Improved. The fine-tuned answer was more practical, although the generated code was still truncated in the saved CSV.

### Example 3

**Prompt**: Liet ke 5 nguyen tac thiet ke UI/UX.

**Base**: The base model produced a verbose answer and started listing principles, but it was not very compact.

**Fine-tuned r16**: The fine-tuned model gave a clearer numbered structure with principles such as conversion, responsiveness, simplicity, and compatibility.

**Comment**: Improved in structure, but still not perfect because some points were generic.

### Example 4

**Prompt**: Tom tat su khac biet giua LoRA va QLoRA.

**Base**: The base model recognized LoRA and QLoRA, but the explanation was vague.

**Fine-tuned r16**: The fine-tuned model made a serious factual mistake by expanding LoRA as "Layer-wise Adaptive Regularization Optimization" instead of "Low-Rank Adaptation."

**Comment**: Degraded. This is an important failure case and shows that fine-tuning does not guarantee factual correctness.

### Example 5

**Prompt**: Phan biet prompt engineering, RAG, va fine-tuning.

**Base**: The base model explained the three approaches, but framed them too generally as ways to improve model performance.

**Fine-tuned r16**: The fine-tuned answer was more instruction-like and gave a clearer starting explanation of prompt engineering, RAG, and fine-tuning.

**Comment**: Slightly improved, but still needs more precise separation: prompt engineering changes the input, RAG retrieves external knowledge, and fine-tuning changes model behavior through training.

## 5. Conclusion ve Rank Trade-off

In this experiment, rank 64 achieved the best quantitative result because it had the lowest eval loss and perplexity. This means the larger adapter capacity helped the model fit the Vietnamese instruction-following dataset better. However, rank 64 also used 14,745,600 trainable parameters, which is four times larger than rank 16 and eight times larger than rank 8. For this lab, I would choose rank 16 as the best ROI option because it gave a clear improvement over rank 8 while remaining much smaller than rank 64. Rank 16 also had the lowest recorded peak VRAM in my run, although small VRAM differences can vary between Colab sessions. Rank 64 is useful when quality is the main goal and GPU memory is available, but on a small 200-sample dataset, it may have higher overfitting risk. If I deployed this adapter in a practical setting, I would start with rank 16, then only move to rank 64 if a larger eval set showed meaningful quality gains.

## 6. What I Learned

- LoRA rank controls the capacity of the adapter: higher rank can improve perplexity, but it increases trainable parameters and memory usage.
- QLoRA makes fine-tuning a 3B model possible on a Tesla T4 by loading the base model in 4-bit and training only lightweight LoRA weights.
- Quantitative metrics such as perplexity are useful, but qualitative checks are still necessary because the fine-tuned model can still make factual mistakes, such as the incorrect LoRA definition in one test prompt.
