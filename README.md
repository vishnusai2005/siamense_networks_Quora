# 🔍 Duplicate Question Detection with a Siamese BiLSTM

**A deep-learning system that decides whether two differently worded questions are asking the same thing — trained from scratch in PyTorch on 400K+ real Quora question pairs.**

![Python](https://img.shields.io/badge/Python-3.x-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Siamese%20BiLSTM-EE4C2C)
![Task](https://img.shields.io/badge/Task-Semantic%20Similarity-green)
![Dataset](https://img.shields.io/badge/Data-404K%20Quora%20pairs-orange)
![Test Accuracy](https://img.shields.io/badge/Test%20Accuracy-80.67%25-brightgreen)
![F1](https://img.shields.io/badge/Duplicate%20F1-0.751-brightgreen)

---

## 📌 Executive Summary (30-second read)

Every large Q&A platform, help desk and support portal faces the same problem: users ask the same question in many different ways. Duplicates fragment answers, waste moderator time and degrade search quality.

This project builds a **neural duplicate-question detector** that:

- reads two questions and measures how close they are **in meaning**, not just in shared keywords;
- was trained end-to-end on **283,043 question pairs** and evaluated on **60,653 pairs it never saw**;
- reaches **80.67 % test accuracy** and an **F1 of 0.751** on the duplicate class, against a **63.07 % accuracy** you would get by always answering "not duplicate".

| What it demonstrates | Why it matters to a business |
|---|---|
| Custom neural architecture built from scratch (no pre-trained model) | Engineering depth, not just API usage |
| Rigorous train / validation / test discipline | Results that can be trusted, not cherry-picked |
| Threshold tuned on validation data only | Decision rules chosen without peeking at the test set |
| Honest audit of limitations (see below) | Clear understanding of where the model can and cannot be relied upon |

---

## 💼 Business Applications

- **Community Q&A and forums** – merge duplicate threads and surface the best existing answer.
- **Customer support** – route a new ticket to an existing resolved ticket.
- **FAQ and chatbot retrieval** – match a new user phrasing to the canonical question.
- **Search and knowledge bases** – de-duplicate content and improve ranking quality.

---

## 🧠 How It Works

A **Siamese network** passes both questions through the *same* encoder (shared weights), turning each into a fixed-length vector. Similar meaning → vectors close together; different meaning → vectors far apart.

```mermaid
flowchart LR
    A[Question 1] --> T1[Clean + Tokenize + Pad to 22]
    B[Question 2] --> T2[Clean + Tokenize + Pad to 22]
    T1 --> E[Shared Embedding 128-d + Dropout 0.3]
    T2 --> E
    E --> L[Shared Bidirectional LSTM, hidden 128]
    L --> N[Concat both directions → 256-d, L2-normalize]
    N --> D[Euclidean distance]
    D --> C{distance < 0.6947 ?}
    C -- yes --> Y[Duplicate]
    C -- no --> Z[Not duplicate]
```

### Pipeline at a glance

| Stage | Details |
|---|---|
| **Data** | Quora Question Pairs: 404,351 rows; 3 rows with missing text removed → **404,348 pairs** |
| **Class balance** | 255,042 not-duplicate (63.07 %) / 149,306 duplicate (36.93 %) |
| **Preprocessing** | Lower-casing, removal of non-alphanumeric characters, whitespace normalisation, whitespace tokenisation |
| **Vocabulary** | Words seen ≥ 2 times, plus `<PAD>` and `<UNK>` → **52,062 tokens** |
| **Sequence length** | 22 tokens (95th percentile of question-1 length); longer questions truncated, shorter padded |
| **Split** | 70 / 15 / 15 stratified, `random_state=42` → 283,043 train / 60,652 validation / 60,653 test |
| **Encoder** | Embedding (128-d) → Bidirectional LSTM (128 hidden units per direction) → L2-normalised 256-d vector |
| **Size** | ≈ 6.9 M trainable parameters (≈ 6.66 M of them in the embedding table) |
| **Loss** | Contrastive loss, margin 1.5 – pulls duplicates together, pushes non-duplicates at least 1.5 apart |
| **Optimisation** | Adam, learning rate 1e-3, batch size 512, 10 epochs, Apple Silicon (MPS) GPU |
| **Decision rule** | Distance threshold chosen by scanning 300 candidates on the **validation** set for best F1 |

---

## 📊 Results

### Training behaviour

Contrastive loss decreased steadily and smoothly over all 10 epochs (no instability):

| Epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Loss | 0.4069 | 0.3589 | 0.3395 | 0.3233 | 0.3118 | 0.3020 | 0.2935 | 0.2858 | 0.2784 | 0.2722 |

### Held-out test performance (60,653 unseen pairs)

| Metric | Value |
|---|---|
| **Accuracy** | **80.67 %** |
| **F1 (duplicate class)** | **0.751** |
| Validation F1 at the chosen threshold | 0.753 |
| Selected distance threshold | 0.6947 |
| Majority-class baseline accuracy | 63.07 % |

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Not duplicate (0) | 0.87 | 0.82 | 0.84 | 38,257 |
| Duplicate (1) | 0.72 | 0.79 | 0.75 | 22,396 |
| Macro average | 0.79 | 0.80 | 0.80 | 60,653 |

**Reading the numbers:** the model finds **79 % of true duplicates** (recall) and **72 %** of the pairs it flags as duplicates really are (precision). Validation and test F1 are almost identical (0.753 vs 0.751), which indicates the threshold generalises rather than being tuned to the test set.

### Qualitative check on new, hand-written questions

| Question 1 | Question 2 | Distance | Prediction |
|---|---|---|---|
| How do I improve my English speaking skills? | What are the best ways to improve spoken English? | 0.0789 | ✅ Duplicate |
| How can I lose weight fast? | What is the quickest way to reduce body weight? | 0.0824 | ✅ Duplicate |
| What is the capital of India? | How do I learn machine learning? | 0.9518 | ✅ Not duplicate |
| Who is the president of USA? | What is the recipe for chocolate cake? | 1.2090 | ✅ Not duplicate |
| What is artificial intelligence? | Explain the concept of machine learning. | 0.8166 | Not duplicate (related, but different questions) |
| How to bake a cake? | Steps to prepare chocolate flavoured cool cake | 1.1534 | ⚠️ Not duplicate (arguably a miss) |

The model correctly recognises paraphrases that share almost no wording (*"lose weight fast"* ↔ *"quickest way to reduce body weight"*), which is exactly what a keyword matcher cannot do.

> These six pairs are a **sanity check, not an evaluation**. The quantitative results above come from the 60,653-pair test set.

---

## 🔬 Honest Audit: Known Limitations and Issues

I believe a portfolio project should show what is wrong with it, not hide it. This audit was performed on the notebook as submitted.

### Modelling limitations

1. **Padding is not masked in the LSTM.** Sequences are padded with zeros to length 22 and fed to the LSTM without `pack_padded_sequence`. The final hidden state therefore passes through padding tokens, and the backward direction *starts* on padding. Short questions are the most affected. Packing or masking is the standard fix and is the most likely source of easy accuracy gains.
2. **Sequence length is derived from question 1 only** (95th percentile = 22). Roughly the longest 5 % of questions are truncated, and question 2 was not considered when choosing the cutoff.
3. **Vocabulary is built on the full dataset before splitting.** Words that appear only in validation or test pairs can enter the vocabulary. The effect is small (word-frequency level, no labels involved), but a strict pipeline would build it from the training split only.
4. **Mild question overlap between splits.** The split is random at pair level, and Quora questions are reused across pairs. Replicating the notebook's split shows that about **6.1 % of test pairs contain at least one question that also appears in training** (0.2 % have both). The leakage is modest, but a grouped split by question ID would give a stricter estimate.
5. **No pre-trained embeddings.** Embeddings are learned from scratch, so rare words fall back to `<UNK>` and cross-domain generalisation is limited (see the cake example above).
6. **Limited evaluation.** Only accuracy, precision, recall and F1 at a single threshold are reported. ROC-AUC / PR-AUC, per-length error analysis and a classical baseline (e.g. TF-IDF + cosine similarity) are not included.
7. **No validation loss per epoch, early stopping or saved checkpoint.** Training runs a fixed 10 epochs and the trained model is not persisted (`torch.save` is absent), so results require re-training to reproduce.

### Code-quality issues

| Issue | Location | Impact |
|---|---|---|
| Hard-coded absolute path to a personal machine for `questions.csv` | Data-loading cell | Notebook does not run on another machine without editing |
| `dropout=0.3` passed to a single-layer `nn.LSTM` | Model definition | PyTorch warns that it has **no effect**; the only active dropout is on embeddings |
| Variable `labels` reused: first a list of plot labels, later the target array | EDA vs. split cells | Order-dependent bug risk if cells are re-run out of sequence |
| `train_epoch` relies on globals (`model`, `optimizer`, `criterion`, `device`) | Training cell | Harder to test or reuse |
| Label inversion `labels = (1 - labels)` inside the training loop | Training cell | Correct for this contrastive loss (0 = similar), but undocumented and easy to misread |
| Typos: `DUPLIUCATE` in output, "selectiong", "Train/validation/test/split" | Several cells | Cosmetic; visible in the printed output |
| Full `q1_indices` list printed, a stray cell that outputs a `DataLoader` object, and ~10 trailing empty cells | Mid / end of notebook | Notebook clutter; non-sequential execution counters show cells were re-run out of order |

### Suggested next steps

- [ ] Add `pack_padded_sequence` (or attention / mean pooling over non-pad positions)
- [ ] Group the split by question ID and report the change in metrics
- [ ] Build the vocabulary from the training split only
- [ ] Add ROC-AUC, PR-AUC and a TF-IDF cosine-similarity baseline
- [ ] Try pre-trained embeddings (GloVe / fastText) and a 2-layer or attention-based encoder
- [ ] Save the best checkpoint and expose `predict_pair()` as a small API or CLI
- [ ] Replace the hard-coded path with a relative `data/` path

---

## 🚀 Getting Started

### 1. Clone and install

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
pip install torch numpy pandas matplotlib seaborn scikit-learn jupyter
```

### 2. Add the data

Download the Quora Question Pairs file and place it at `data/questions.csv`. Expected columns: `id, qid1, qid2, question1, question2, is_duplicate`.

> **Before running:** change the hard-coded path in the data-loading cell to `data/questions.csv`.

### 3. Run

```bash
jupyter notebook siamese_bilstm_quora.ipynb
```

Run cells **top to bottom**. The notebook automatically uses an Apple-Silicon GPU (`mps`) when available and falls back to CPU otherwise.

### 4. Try your own questions

```python
distance, prediction = predict_pair(
    "How can I lose weight fast?",
    "What is the quickest way to reduce body weight?"
)
# distance ≈ 0.08, prediction = 1 (duplicate)
```

### Suggested repository layout

```
├── siamese_bilstm_quora.ipynb   # full pipeline: EDA → training → evaluation → inference
├── data/
│   └── questions.csv            # Quora Question Pairs (not committed if large)
├── assets/
│   └── confusion_matrix.png     # export from the notebook
└── README.md
```

---

## 🛠️ Tech Stack

**Python · PyTorch · NumPy · pandas · scikit-learn · Matplotlib · Seaborn · Jupyter**

## 🎯 Skills Demonstrated

Deep learning for NLP · Siamese / metric-learning architectures · Contrastive loss · Recurrent networks (BiLSTM) · Text preprocessing and vocabulary design · Stratified data splitting · Threshold calibration on a validation set · Classification metrics and error analysis · Critical self-review of an ML pipeline

---

## 👤 Author

**Vishnusai Vydhyam**
Final-year B.Tech, Computer Science Engineering (AI & ML), Mohan Babu University, Tirupati
Seeking ML, Data Science and AI Engineer roles.

📫 Connect on [LinkedIn](https://www.linkedin.com/) · 💻 [GitHub](https://github.com/)

*If this project is useful or interesting, a ⭐ on the repository is appreciated.*