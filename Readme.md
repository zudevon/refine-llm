README Outline — LLM Fine-Tuning for Loan Decision Adjudication
(PDF requirements audited — gaps noted inline)

1. Project Overview
Fine-tune a pre-trained LLM to evaluate personal loan applications against a structured credit ruleset and explain accept/reject/flag decisions in natural language.

Input: applicant profile fields → Output: decision + rule-cited explanation
Dataset: fine_tune_llm_credit_rules.json (10 rules across Eligibility, Creditworthiness, FinancialStability, LoanSuitability groups)
Base framework: HuggingFace Transformers + PyTorch + PEFT (LoRA)
2. Dataset Preparation
10 rules were converted into instruction-style prompt/completion pairs for supervised fine-tuning. Synthetic test cases were generated to augment the small dataset.

2a. Rule Parsing — extracted id, field, operator, value, severity, action_on_fail from each rule
2b. Prompt/Completion Format — each example formatted as: "Evaluate this applicant against [RULE-ID]: [applicant data]" → completion explains the ruling and cites the threshold
2c. Test Case Generation — synthesized borderline pass/fail cases per rule (e.g. credit score of 669 vs. 670) to give the model edge-case exposure
2d. Tokenization — special tokens (<BOS>, <EOS>) added; sequences padded/truncated to fixed max length; rationale: consistent tensor shapes required for batching
2e. Train/Validation Split — discuss ratio and why you stratified by severity (CRITICAL rules must appear in both splits)
⚠ Gap from PDF — Dataset size: The provided JSON has only 10 rules, which is extremely small for fine-tuning. Valid reason: this is a provided sample dataset for the challenge. Synthetic cases were generated to compensate. A production system would require a much larger labeled dataset.

3. Model Selection
[Model name] was chosen for its instruction-following ability and small enough footprint to fit within a 12GB VRAM budget.

Justify pre-trained base choice (e.g. GPT-2 for simplicity, Phi-2 for size/capability balance, or Mistral-7B with 4-bit quantization)
Why generative over classifier: the challenge requires natural language explanations, not just a binary label
Source: HuggingFace transformers library
4. Why Adapters Instead of Full Fine-Tuning (LoRA / PEFT)
Full fine-tuning requires updating every weight in the model — impractical on consumer hardware. LoRA injects small trainable matrices into frozen layers, cutting VRAM usage by ~70% with minimal accuracy tradeoff.

Full fine-tuning problem — a 7B model needs ~56GB VRAM at fp32; even fp16 needs ~28GB
LoRA (Low-Rank Adaptation) — decomposes weight updates as two small matrices of rank r; only those ~0.5–3% of parameters are trained
No catastrophic forgetting — base weights frozen; general language ability preserved
Practical outcome on this hardware — fits on RTX 3060 12GB; enabled use of a more capable base model than would otherwise be possible
Reference: Hu et al. 2021, "LoRA: Low-Rank Adaptation of Large Language Models"
⚠ Gap from PDF — TensorFlow: The challenge listed PyTorch or TensorFlow. Valid reason: PyTorch was used exclusively. HuggingFace Transformers and PEFT are PyTorch-first; TensorFlow support for modern LLMs and LoRA adapters is significantly behind. PyTorch is the current industry standard for LLM research and fine-tuning.

5. Training Configuration
Hyperparameters were chosen to prevent overfitting on a small dataset while making full use of the GPU.

Optimizer: AdamW with weight decay (prevents overfitting on small dataset)
Learning rate + linear warmup scheduler
LoRA rank r, alpha, target modules (e.g. q_proj, v_proj)
bf16=True — halves VRAM, safe on RTX 3060 Ampere architecture
Gradient checkpointing — trades compute for memory on longer sequences
Gradient accumulation — achieves larger effective batch size without extra VRAM
6. Training Loop
Standard supervised fine-tuning loop. Loss is masked to completion tokens only so the model learns to answer, not to regenerate the prompt.

Forward pass
Cross-entropy loss — masked to completion tokens only (critical fix for the "model asks questions" behavior)
Backpropagation + AdamW step
Validation loss checked each epoch; best checkpoint saved
⚠ Gap from PDF — Separate scripts: The challenge asked for separate Python scripts (data_prep.py, train.py, eval.py). Valid reason: a Jupyter notebook was used instead. This matches the format of the referenced textbook (Hands-On LLMs, Chapter 12) and is better suited to iterative experimentation, inline documentation, and visualizing training curves alongside the code.

7. Evaluation & Analysis
Model was tested on held-out examples it had not seen during training.

Quantitative: decision accuracy (ACCEPT/REJECT/FLAG_REVIEW) per rule
Qualitative: sample dialogues — does the model cite the correct rule ID and numeric threshold?
Strengths: correctly applies CRITICAL rules (hard boundaries like credit score ≥ 670)
Weaknesses: occasionally generates a clarifying question instead of a decision — caused by training examples missing <EOS> after completions; model continued into Q&A mode (see §6 fix)
8. How to Run
Clone repo, create venv, pip install -r requirements.txt
Activate venv: venv\Scripts\activate
Launch: jupyter notebook notebook.ipynb