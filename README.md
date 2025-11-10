# SABSP: Self‑Adapting Big/Small Predictor

End‑to‑end system for next‑outcome prediction using:
- Sliding-window sequence modeling (90 tokens)
- Multi‑scale context features (micro/meso/macro)
- **UPGRADED** Transformer with enhanced LoRA adaptation
- High‑quality synthetic data
- **SEAL-ONLY Training Mode**:
  - ✅ SEAL Self‑Edit RL (generate and learn from self‑edits)
  - ❌ Intuition Engine (DISABLED)
  - ❌ Policy Edit Module (DISABLED)

--------------------------------------------------------------------------------

## High‑Level Flow

```
Raw CSV/Excel → Prepare Data (sliding 90) → Feature Extraction (60-dim)
       │                                    └─ Pattern Scores (5)
       └─ (No synthetic curriculum, all data used equally)
                    ↓
            Training Loop (CrossEntropy loss)
                    │
                    ▼
             SABSP Transformer
         (LoRA + MultiScaleAttention)
                    ↓
             Predictions + Conf
                    │
                    ▼
               SEAL Meta‑Learning
   (Self‑edits via HQ generator + inner loop fine-tuning)
             Every 5 Epochs
```

--------------------------------------------------------------------------------

## Key Modules (files/classes)

- custom_bigsmallmodel.py
  - SABSPredictor: Orchestrates data, training, eval
  - SABSPTransformer: Core model (token/pos emb, **6×Transformer**, LoRA, heads)
  - MultiScaleAttention: Attention over micro/meso/macro context features
  - SEALSelfEditGenerator: **PRIMARY COMPONENT** - Nested RL for self‑edit generation and application
  - HighQualitySyntheticGenerator: Hybrid HQ generator for SEAL self-edits
  - ~~PolicyEditModule~~: (DISABLED)
  - ~~IntuitionEngine~~: (DISABLED)
  - RewardCalculator, MultiScalePatternAnalyzer, ExplainablePredictor, RiskManager
  - EarlyStopping and utility loaders

- synthetic_bigsmall_generator.py
  - HighQualitySyntheticGenerator: Hybrid HQ generator (Markov + motif + context) - **93-95% quality**

--------------------------------------------------------------------------------

## Data Preparation

- Source: new_train.xlsx column Big_Small (values 'Big'/'Small')
- Sliding window: sequence_length=90 (no historical leakage)
- For each index i:
  - Input: data[i-90 : i]
  - Target: data[i]
- Multi‑scale features (60 total):
  - Micro (20): last 5 outcomes
  - Meso (20): last 12–20 outcomes
  - Macro (20): full 90 outcomes
- Pattern scores (5): [run, alternation, balance, anomaly, trend]
- Chronological split: first 80% train, last 20% test
- StandardScaler fit on training features only; applied to val/test
- **No shuffling**: DataLoader uses shuffle=False to preserve data quality and temporal order

~~Synthetic augmentation~~: **REMOVED** - No curriculum learning, all training data used equally

--------------------------------------------------------------------------------

## Model Architecture

**🚀 UPGRADED SABSPTransformer**
- **Enhanced Capacity**:
  - hidden_dim: **256** (previously 128)
  - num_layers: **6** (previously 4)
  - num_heads: **8** (unchanged)
  - lora_rank: **16** (previously 8)
  - dropout: **0.35** (previously 0.45)

- Embeddings:
  - TokenEmbedding: vocab_size=2 → hidden_dim=256
  - PositionEmbedding: max_seq_len=90 → hidden_dim=256
- Transformer stack (6 layers):
  - MultiheadAttention (8 heads, dropout=0.35)
  - LoRA adapters (rank=16) for attention and FFN
  - FFN with ReLU + dropout
  - LayerNorm + residuals
- Context processors:
  - micro_processor: Linear(20→context_dim/3) + ReLU + dropout
  - meso_processor: Linear(20→context_dim/3) + ReLU + dropout
  - macro_processor: Linear(20→context_dim/3) + ReLU + dropout
  - context_integrator: Linear(context_dim→context_dim)
- MultiScaleAttention:
  - Per‑scale q/k/v projections over integrated context
  - Learnable scale weights (micro/meso/macro)
  - Pattern score weighting (5‑way)
  - Anomaly gate
- Heads:
  - classifier: hidden→hidden/2→2 (dropout)
  - confidence_estimator: hidden→hidden/2→1 (Sigmoid)

Outputs:
- logits (2), confidence (0..1), anomaly_scores, attention_info

--------------------------------------------------------------------------------

## Feature Extraction

- Micro (last 5):
  - Big/Small ratios, last token, run stats, transitions, alternation, flags
- Meso (last ~12–20):
  - Quarter segment ratios, trends, run stats by class, alternation rate
  - Transition symmetry, balance deviation, flags
- Macro (full 90):
  - 5 segments big ratios + trend/volatility
  - Periodic pattern strengths (period 2–5 proxy)
  - Global run stats, class deltas
- Pattern scores (5):
  - run_strength, alternation_strength, balance_strength,
    anomaly_strength (long runs/imbalance), trend_strength

All features normalized by StandardScaler (fit on train).

--------------------------------------------------------------------------------

## Meta‑Learning Components

**🔥 SEAL-ONLY MODE (Primary Component)**

SEALSelfEditGenerator (True SEAL)
- **Outer loop** (RL policy over self‑edit types; 16 actions):
  - 0–3: target run length variations
  - 4–7: alternation strength modifications
  - 8–11: balance ratio adjustments
  - 12–15: similarity band variations
  
- **HQ generation** (ONLY generator used):
  - Uses HighQualitySyntheticGenerator exclusively (93-95% quality)
  - Methods: generate_sequence_hybrid() (primary), markov, motif, context-aware (fallbacks)
  - Generates candidates, selects best per action objective
  
- **Rewards** (accuracy-focused):
  - Base reward: 0.5
  - Action type bonuses: run length (+0.1), alternation (+0.15)
  - Quality checks: realistic balance (+0.2/-0.1), realistic run lengths (+0.1)
  - ~~NO HQ bonus~~ (removed - HQ is the only generator)
  - Policy updated via REINFORCE over recent edits
  
- **Inner loop** (actual fine-tuning on self-edits):
  - Extracts features from 12 generated edits (micro+meso+macro, 60-dim)
  - Normalizes using existing StandardScaler
  - Fine-tunes model for 2 epochs with AdamW (lr = base_lr * 0.1)
  - Loss: CrossEntropyLoss (accuracy-focused, NO confidence calibration)
  - Returns: **actual accuracy improvement** (acc_after - acc_before)
  - Debug logging: Shows loss trajectory, correct counts, learning rate

- **Mistake Recording**:
  - Threshold: 0.51 (accepts most mistakes for continuous learning)
  - Records high-confidence wrong predictions for self-edit generation
  
- **Triggers**:
  - Every 5 epochs during training (if ≥10 mistakes recorded)
  - Meta-step generates 12 self-edits, applies 2 inner gradient steps

- **Logging**:
  - Policy update stats: avg/min/max rewards, policy loss, edits updated
  - Inner loop: acc_before, acc_after, improvement delta
  - Warning when improvement ≈ 0 (shows loss, correct counts, LR)

**~~IntuitionEngine~~: DISABLED**
**~~PolicyEditModule~~: DISABLED**

--------------------------------------------------------------------------------

## Training

- **Loss Function**:
  - Primary: CrossEntropyLoss (accuracy-focused)
  - Auxiliary: MSE(confidence vs correctness)
  - Anomaly regularization: L1 to center at 0.5
  
- **Optimizer**: AdamW (default lr varies by setup)
- **Scheduler**: OneCycleLR (static schedule, NOT dynamic)
  - **Note**: Dynamic LR NOT currently implemented
  
- **Regularization**:
  - Dropout: **0.35** (reduced from 0.45 for upgraded model)
  - Weight decay: 0.12
  - Feature noise: 0.10 (Gaussian on context features)
  - Label smoothing: 0.08
  - EarlyStopping: patience=20
  - ~~Optional EMA + SWA~~
  
- **Data Handling**:
  - DataLoader: shuffle=**False** (preserves temporal order and data quality)
  - ~~No curriculum learning~~ (all data used equally each epoch)
  - Batch size: configurable (default 64)
  
- **SEAL Meta-Learning**:
  - Triggered: Every 5 epochs
  - Generates: 12 self-edits per meta-step
  - Inner loop: 2 gradient steps on self-edits
  - Learning rate: base_lr * 0.1 (conservative fine-tuning)

**Training Configuration Example**:
- Epochs: 40
- Dropout: **0.35** (upgraded model)
- LR: 4e‑4 (with OneCycleLR schedule)
- Label smoothing: 0.08
- Weight decay: 0.12
- Feature noise: 0.10
- Val split: 25%
- Early stop patience: 20
- Hidden dim: **256**, Layers: **6**, LoRA rank: **16**

--------------------------------------------------------------------------------

## Evaluation

- Batched inference on test split
- Accuracy, confidence calibration (bucketed), classification report, confusion matrix
- Optional ensemble over perturbed attention scale weights
- Adaptive threshold search for “Big” probability (optional)
- High‑confidence segment stats

Outputs:
- predictions, confidences, anomaly scores, calibration map, threshold info

--------------------------------------------------------------------------------

## Continuous Learning (Online)

record_outcome(actual)
## ~~Continuous Learning (Online)~~: **DISABLED**

**Note**: Current implementation is TRAINING-ONLY mode. No online learning during inference.

--------------------------------------------------------------------------------

## Synthetic Data (High Quality)

HighQualitySyntheticGenerator (external file)
- **Hybrid generation**: Blends Markov, motifs, and context to reach **93–95% quality**
- Methods used by SEAL:
  - Primary: `generate_sequence_hybrid()` (best quality)
  - Fallbacks: `generate_sequence_markov()`, `generate_sequence_motif_based()`, `generate_sequence_context_aware()`

**In SEAL Self-Edits**:
- HQ generator used **exclusively** for all self-edit generation
- Generates 12 edits per meta-step (every 5 epochs)
- No manual edits, no curriculum, no stratification
- Selection based on action type objectives (run length, alternation, balance, similarity)

**~~In Training Data~~**: NO synthetic data augmentation (removed)

--------------------------------------------------------------------------------

## Logging & Monitoring

**Epoch Logs**:
- Train/Val accuracy/loss every 5 epochs (or epoch 0)
- Misclassification diagnostics (optional)

**SEAL Meta‑Learning** (every 5 epochs):
- Mistake count threshold check (need ≥10)
- Per‑edit rewards: avg/min/max
- Policy update: loss, number of edits updated
- **Inner loop details**: acc_before, acc_after, improvement delta
- **Debug logging** (when improvement ≈ 0):
  - Loss trajectory during fine-tuning
  - Correct counts before/after
  - Learning rate used

**~~Policy Edit Module~~**: DISABLED
**~~Intuition Engine~~**: DISABLED

**Evaluation Metrics**:
- Accuracy, calibration, confusion matrix, classification report

--------------------------------------------------------------------------------

## How to Run

Training + Eval
```
python custom_bigsmallmodel.py
```

Predict next token (example in main)
- See final section of main() for demonstration

Continuous learning
- Use predictor.predict_next(...) then predictor.record_outcome(...)
- SEAL meta‑learning triggers automatically over time

--------------------------------------------------------------------------------

## Configuration Knobs (selected)

- Data: sequence_length, synthetic_ratio, quality_threshold
- Model: hidden_dim, num_layers, num_heads, dropout, lora_rank
- Training: epochs, batch_size, learning_rate, weight_decay, label_smoothing, focal
- Regularization: feature_noise, EMA/SWA
- Meta:
  - Intuition: memory_size, intuition_strength
  - PolicyEdit: state_dim, action_dim, entropy_coef, policy LR
  - SEAL: num_inner_steps, inner_epochs, HQ generator usage

--------------------------------------------------------------------------------

## Current Limitations / TODO

- SEAL inner loop (_apply_gradient_updates) uses a simplified placeholder.
  - TODO: build proper mini‑dataset from edits (features + normalization) and run a short, controlled fine‑tune to produce measurable improvement.
- Intuition memory retrieval can be upgraded to top‑k similarity with decay (optional).
- Reward shaping for PolicyEdit may benefit from normalized rewards/advantages to stabilize scale.

--------------------------------------------------------------------------------

## Folder Structure (relevant)

```
SEAL/Custom_model/
|
|custom_bigsmallmodel.py        # main implementation
│
├─ synthetic_bigsmall_generator.py   # HQ generator
├─ bigsmall_patterns.json            # pattern knowledge
├─ new_train.xlsx                    # training data
└─ ARCHITECTURE.md                   # this document
```