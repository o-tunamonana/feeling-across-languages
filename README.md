# Feeling Across Languages

**English-to-Chinese cross-lingual transfer for emotion recognition, tested on Chinese stand-up comedy**

> 用英文情绪数据训练的模型，能听懂中文脱口秀里的情绪吗？

A multilingual model fine-tuned only on English emotion data recognizes some emotions in Chinese stand-up comedy, but its macro-F1 falls from **0.625 on English to 0.226 on Chinese**. It reads emotions that are stated outright and misses emotions carried by puns, irony and cultural references: **58 of 69 punchlines labeled joy were missed.**

*Una Qian · MGSC 673 individual project, McGill University (Master of Management in Analytics)*

---

## The question

Most labeled emotion data is in English, while emotion recognition is used for mental health tools, customer feedback analysis and content moderation in many languages. This project asks: **can a model trained to recognize emotions using only English text recognize the same emotions in Chinese text it never saw in training?**

I test on Chinese stand-up comedy for two reasons. I perform stand-up in Chinese, so I can judge the intent of each line, and comedy is a hard test: humor depends on timing, irony and shared culture. The test involves a double shift, in **language** and in **genre**.

The task is multi-label classification: each sentence can carry any of six emotion groups (anger, disgust, fear, joy, sadness, surprise) or neutral.

## Data

| Data | Source | Size | Use |
| --- | --- | --- | --- |
| [GoEmotions](https://huggingface.co/datasets/google-research-datasets/go_emotions) ("simplified") | English Reddit comments, Google Research | 43,410 train / 5,426 validation / 5,427 test | Training and English evaluation |
| S1 | A televised Chinese stand-up set, transcribed by me | 186 lines | Zero-shot evaluation and emotion curve |
| S2 | My own stand-up script | 81 lines | Zero-shot evaluation and emotion curve |

GoEmotions' 27 emotions are grouped into six Ekman groups plus neutral with the dataset's published mapping (for example, amusement and gratitude map to joy). I hand-labeled every Chinese line with the same seven groups, at most two labels per line, keeping the lines in order so each set reads as a sequence. Punchlines are labeled joy, following the GoEmotions rule that amusement belongs to joy.

Stand-up is far more neutral than Reddit (55% vs 33% of texts) and less joyful (26% vs 40%): most lines are setup, and the emotional payoff sits in a few punchlines. Fear (6 lines), disgust (8) and sadness (13) are too rare in the Chinese set for reliable per-group scores.

![Share of texts per emotion group, English vs Chinese](figures/03_english_vs_chinese_distribution.png)

## Approach

Two models, both trained on English only, both producing seven independent sigmoid outputs trained with binary cross-entropy:

- **Baseline: BiLSTM from scratch.** Embeddings (128) → bidirectional LSTM (128 per direction) → mean pooling → dropout (0.3) → linear layer. It shares the XLM-R tokenizer, but its embeddings are learned from English only, so it is a control for what happens without multilingual pre-training.
- **Main model: fine-tuned XLM-RoBERTa (base).** A transformer pre-trained on about 100 languages, including Chinese. Its first-token (`<s>`) representation → dropout (0.1) → linear layer; all weights fine-tuned.

| Setting | BiLSTM | XLM-R fine-tuned |
| --- | --- | --- |
| Optimizer | Adam, lr 1e-3 | AdamW, lr 2e-5, weight decay 0.01, linear schedule, 10% warmup |
| Batch size / epochs | 64 / 5 | 64 / 3 |
| Model kept | Last epoch | Epoch with best validation macro-F1 |
| Hardware | Colab T4 GPU | Colab T4 GPU, mixed precision (fp16) |

The main metric is **macro-F1**, which weights rare groups like fear equally with joy. Accuracy would mislead: always predicting neutral scores well on the Chinese set while learning nothing, so that is reported as a naive baseline.

## Results

| Model | English test macro-F1 | Chinese macro-F1 |
| --- | --- | --- |
| Always predict neutral (naive baseline) | — | 0.101 |
| BiLSTM, trained from scratch | 0.542 | 0.138 |
| **XLM-R, fine-tuned** | **0.625** | **0.226** |
| XLM-R, frozen encoder, `<s>` token | 0.050 | 0.008 |
| XLM-R, frozen encoder, mean pooling | 0.158 | 0.083 |

All Chinese scores use a 0.5 threshold.

**1. Transfer comes from multilingual pre-training.** Fine-tuned XLM-R more than doubles the naive baseline on Chinese, while the BiLSTM barely beats it. Still, XLM-R keeps only about a third of its English performance.

**2. The BiLSTM overfits; XLM-R does not.** BiLSTM validation loss bottoms at epoch 3 (0.2455) and rises to 0.2530 by epoch 5 while training loss keeps falling. XLM-R's validation loss falls every epoch.

<p float="left">
  <img src="figures/04_bilstm_loss.png" width="45%" alt="BiLSTM training vs validation loss" />
  <img src="figures/05_xlmr_loss.png" width="45%" alt="XLM-R training vs validation loss" />
</p>

**3. Lower thresholds help Chinese, not English.** Tuning one threshold per group on the *English* validation set (never on the Chinese set, which would leak test answers) raises Chinese macro-F1 by 13%. The model is less confident on Chinese, so correct labels often sit below 0.5.

| Threshold | English test macro-F1 | Chinese macro-F1 |
| --- | --- | --- |
| Fixed 0.5 | 0.625 | 0.226 |
| Tuned per group on English validation | 0.624 | 0.255 |

**4. Freezing the encoder fails.** With the `<s>` token the frozen model collapses, likely because XLM-R was pre-trained to predict masked words, never to summarize a sentence in `<s>`. Mean pooling triples English F1, supporting that explanation, but stays far below fine-tuning, and its Chinese score falls below the naive baseline.

### What transfers and what doesn't

| Group | Lines | Recall | F1 | What the lines look like |
| --- | --- | --- | --- | --- |
| neutral | 147 | 0.82 | 0.69 | Setup and scene-setting |
| surprise | 38 | 0.24 | 0.26 | Questions, twists, "原来" (so it turns out) |
| fear | 6 | 0.17 | 0.22 | Worry about bad luck |
| joy | 69 | 0.16 | 0.23 | Punchlines |
| sadness | 13 | 0.08 | 0.12 | Self-deprecating stories |
| anger | 32 | 0.03 | 0.06 | Complaints made through rhetorical questions |
| disgust | 8 | 0.00 | 0.00 | — |

The model retreats to neutral when unsure. Surprise transfers best, likely through surface cues such as question marks and 原来. Anger transfers worst: Reddit anger is explicit, while stand-up complaints come as rhetorical questions.

### Emotion curves through a set

Each line is scored by XLM-R and smoothed with a 5-line rolling mean; the strip underneath shows my labels.

![S1 emotion curve](figures/06_emotion_curve_S1.png)
![S2 emotion curve](figures/07_emotion_curve_S2.png)

Both curves spike in joy at the end, and stand-up sets are written to end on their biggest laugh. But the model gets there for a different reason. In S1 the spike comes from the closing "thank you, everyone" (P(joy) = 0.98, since gratitude maps to joy in GoEmotions), while the actual closing punchline scores 0.28. In S2 the model reacts to words of confidence, admiration and invitation. **The comedian sees the biggest laugh; the model sees the most positive words.**

### Which punchlines are missed

The missed punchlines fall into five types:

| Failure type | Why it is hard |
| --- | --- |
| Puns and wordplay | The joke lives in sound or shared characters, not meaning |
| Chinese cultural references (e.g. Labubu, the Calabash Brothers) | Requires pop-culture knowledge absent from Reddit |
| Solemn idioms applied to trivial acts | The humor is the mismatch |
| Irony | The literal words are calm; the attitude is mocking |
| Near misses | The probability is moderate but just under the threshold |

In each case the emotion is not in the words but in a gap the listener resolves: the setup builds an expectation and the punchline breaks it (incongruity resolution). A model that reads one line at a time, with no access to sound, cannot see that gap.

## Limitations

The Chinese results are a small, single-annotator case study: they show *where* transfer breaks rather than measure it precisely.

- **Small test set:** 267 lines; per-group scores for fear, disgust and sadness are indicative only.
- **One annotator:** agreement between annotators could not be measured.
- **Label rules differ:** I labeled punchlines as joy, but GoEmotions sometimes labels jokes neutral.
- **Intent, not response:** labels show what a line is meant to do, not whether it got a laugh.
- **Two shifts at once:** the design cannot separate the effect of language from that of genre.
- **Lines read alone:** a punchline depends on a setup several lines earlier.
- **Limited tuning:** one run and one seed per configuration.

**Next steps:** use audience laughter timestamps as labels, separate the two shifts (translated Reddit comments, English stand-up transcripts), feed the previous few lines as context, and measure how much a few hundred labeled Chinese lines improve on zero-shot transfer.

## Ethics and data

- **Unequal performance:** deployed in Chinese for screening or moderation, this model would miss most emotions, including nearly all anger. Validate on the target language first.
- **Cultural bias:** labels reflect how English-speaking Reddit users express emotion, so indirect complaint, irony and self-deprecation read as neutral.
- **Offensive training data:** Reddit text includes profanity and insults that may teach unwanted associations; this was not audited.
- **Misuse:** this is a tool for analyzing scripts, not for judging or profiling people.
- **Transparency:** S1 labels were drafted with an AI assistant and reviewed by me.
- **Data in this repo:** S1 transcribes another comedian's televised set; it was used for analysis only, and **its text is not redistributed here.** The text of S2 is also not included. [`data/chinese_labels.csv`](data/chinese_labels.csv) holds the set, line number and my labels for all 267 lines, without line text. See [`data/README.md`](data/README.md).

## Repository layout

```
├── README.md
├── notebooks/
│   └── feeling_across_languages.ipynb   # full run with saved outputs (line text removed)
├── figures/                             # charts exported from the notebook outputs
├── data/
│   ├── chinese_labels.csv               # labels only, no line text
│   └── README.md
├── requirements.txt
└── LICENSE
```

## How to run

The notebook runs top to bottom on Kaggle or Google Colab with a GPU (about 40 minutes on a T4).

1. Turn on a GPU and internet access (GoEmotions and `xlm-roberta-base` download from Hugging Face).
2. Install dependencies: `pip install -r requirements.txt` (Colab and Kaggle already have most of them).
3. Run all cells.

The English part (training, English evaluation, threshold tuning on English validation) runs as is. The Chinese evaluation needs a file `chinese_test.csv` with columns `set_id, line_no, text, label`, which is not included (see the data note above). With your own Chinese lines in that format, the notebook evaluates them the same way.

## Model weights

The fine-tuned XLM-R checkpoint is over 1 GB, so it is not stored in this repository.

> 🤗 Hugging Face model card: *coming soon* <!-- TODO: add the Hugging Face model link once uploaded -->

## A note on reproducibility

Numbers in this README come from the run reported in my write-up. The notebook in this repo is a later full rerun, and because GPU training is not fully deterministic, its saved outputs differ slightly: for example XLM-R English/Chinese macro-F1 0.627 / 0.233 (tuned thresholds: 0.637 / 0.257), and 57 rather than 58 of 69 joy punchlines missed. The conclusions are the same. The charts are from the notebook run.

## References

- Conneau, A., et al. (2020). Unsupervised cross-lingual representation learning at scale. *ACL 2020*. [arXiv:1911.02116](https://arxiv.org/abs/1911.02116)
- Demszky, D., et al. (2020). GoEmotions: A dataset of fine-grained emotions. *ACL 2020*. [arXiv:2005.00547](https://arxiv.org/abs/2005.00547)
- Ekman, P. (1992). An argument for basic emotions. *Cognition and Emotion*, 6(3–4), 169–200.
