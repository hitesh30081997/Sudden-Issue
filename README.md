# Noise-Robust Spoken Language Understanding with Knowledge Distillation

This repository trains a speech model to understand spoken commands in **noisy** audio by learning from a strong, frozen teacher model that hears the **clean** version of the same audio.

The model goes directly from speech to meaning, without a separate speech-to-text step:

```
Audio:   "wake me up at five am"  (with background noise)
Output:  {'scenario': 'alarm'| 'action': 'set'| 'entities': [{'type': 'time'| 'filler': 'five am'}]}
```

- **Intent** = scenario + action (`alarm_set`)
- **Entities (slots)** = type and value pairs (`time = five am`)

The `|` separators are intentional: the teacher checkpoint writes `|` where a Python dict would have `,`.

## How it works

```
clean audio ──> TEACHER (frozen): Conformer encoder ──> Transformer decoder ──> semantics
                                        │                      │
                                     kd_enc            kd_dec, kd_tok, seq_kd
                                        ▼                      ▼
noisy audio ──> STUDENT: WavLM/HuBERT ──> adapter ──> Transformer decoder ──> semantics
```

| | Teacher | Student |
|---|---|---|
| Model | NVIDIA NeMo `slu_conformer_transformer_large_slurp` | WavLM or HuBERT encoder + adapter + teacher-shaped decoder |
| Input in training | Clean audio (default) | Noisy audio, 5 dB SNR by default |
| Weights | Frozen | Trained |

**Student architecture**

1. **Encoder:** a pretrained WavLM/HuBERT model. Its CNN feature extractor is frozen. A learned weighted sum combines all Transformer layers.
2. **Adapter:** a linear projection to the teacher's dimension, LayerNorm, dropout and 2 Transformer layers.
3. **Decoder:** a copy of the teacher's embedding, decoder and classifier, starting from the teacher's trained weights. It is frozen for the first epoch so the encoder and adapter learn teacher-like features first.

Teacher and student share the same tokenizer and vocabulary, so their outputs can be compared token by token.

## Training loss

```
L = w_ce*ce + w_tok*kd_tok + w_dec*kd_dec + w_enc*kd_enc + w_seq*seq_kd + w_mwer*mwer
```

| Term | What it does | Flag | Default |
|---|---|---|---|
| `ce` | Cross-entropy against the gold label | `--ce_weight` | 1.0 |
| `kd_tok` | KL divergence to the teacher's token probabilities (temperature 2) | `--kd_token_weight` | 1.0 |
| `kd_dec` | Cosine distance between decoder states | `--kd_dec_weight` | 0.5 |
| `kd_enc` | Cosine distance between time-aligned encoder outputs | `--kd_enc_weight` | 1.0 |
| `seq_kd` | Cross-entropy against the teacher's beam-search output | `--seq_kd_weight` | 1.0 |
| `mwer` | Minimum-risk loss on the student's own N-best list. Risk = intent error + (1 − entity F1) | `--mwer_weight` | 0 (off) |

## Files

**Main pipeline**

| File | Purpose |
|---|---|
| `train_seq_kd.py` | Main training script: losses, optimizer, dev evaluation, checkpoints |
| `teacher_nemo.py` | Downloads, loads and wraps the teacher; parses and renders semantics strings |
| `model_seq.py` | Student model (`HubertSemanticSLU`) |
| `seq_dataset.py` | SLURP dataset returning clean audio, noisy audio and the target string |
| `kd_dataset.py` | Audio loading, noise sampling and SNR mixing (also holds an earlier CTC-style KD dataset) |
| `beam_search.py` | Batched beam search used for both teacher and student |
| `metrics.py` | Intent accuracy and SLU-F1 |
| `infer_seq.py` | Runs a trained student on audio files |

**Baseline and supporting code**

| File | Purpose |
|---|---|
| `model.py` | Earlier model: intent classifier + BiLSTM/CTC slot head. Its `LayerWeightedSum` is reused by the student |
| `dataset.py` | SLURP dataset for the CTC baseline |
| `vocab.py` | Character-level CTC vocabulary and slot-tag helpers (also used by the metrics) |
| `vocab_bpe.py` | Optional subword (BPE) vocabulary for the CTC baseline |
| `infer.py` | Inference for the CTC baseline. Its training script, `train.py`, is **not** in this repository |

## Setup

A CUDA GPU is strongly recommended.

```bash
pip install torch torchaudio transformers "nemo_toolkit[asr]" \
            numpy soundfile librosa tqdm tokenizers omegaconf
```

The teacher wrapper is written for NeMo 1.23.0 and 2.7.3. Pin the versions you actually used here.

The teacher checkpoint is downloaded from NVIDIA NGC on first run if it is not found at `--teacher_nemo`.

## Data

**SLURP** (https://github.com/pswietojanski/slurp):

```
slurp/
├── dataset/slurp/train.jsonl, devel.jsonl, test.jsonl
└── audio/
    ├── slurp_real/*.flac
    └── slurp_synth/*.flac
```

**Noise:** provide exactly one of these.

- `--noise_dir`: a folder of noise recordings (e.g. MUSAN noise). Noise is mixed on the fly. Training gets new noise each time; dev uses a fixed seed so scores are comparable between epochs.
- `--noisy_audio_root`: an already mixed copy of SLURP with the same file names.

With `--noise_dir`, also set `--dev_noise_dir` to a separate folder. Otherwise dev uses the same noise files as training.

## Training

```bash
cd "Knowledge Distillation"

python train_seq_kd.py \
    --slurp_jsonl_dir /data/slurp/dataset/slurp \
    --audio_root /data/slurp/audio \
    --noise_dir /data/noise/train \
    --dev_noise_dir /data/noise/dev \
    --hubert_name microsoft/wavlm-base-plus \
    --snr_db 5 \
    --epochs 20 --batch_size 8 \
    --output_dir ./ckpt_seq_kd
```

**Set `--hubert_name`.** Its default is a local path (`/home/hp2/models/Wavlm-base-plus`) that only exists on the original machine.

Useful options:

| Option | Meaning |
|---|---|
| `--eval_teacher` | Also score the teacher on clean and noisy dev audio |
| `--mwer_weight 0.1 --mwer_start_epoch 5` | Turn on minimum-risk training from epoch index 5 (slower) |
| `--beam_size`, `--teacher_beam_size` | Beam sizes, both 32 by default; lower them to save time and memory |
| `--random_decoder` | Do not copy the teacher's decoder weights (ablation) |
| `--layer_fusion single --semantic_layer 10` | Use one encoder layer instead of the weighted sum |

The first run decodes the whole training set with the teacher, which is slow. The result is cached and reused.

**Outputs in `--output_dir`**

| File | Content |
|---|---|
| `best_student.pt` | Checkpoint with the best noisy-dev SLU-F1 |
| `last_student.pt` | Latest epoch |
| `teacher_beam32_train.json` | Cached teacher outputs |
| `seq_kd_args.json` | Arguments used |

## Inference

```bash
python infer_seq.py --ckpt ckpt_seq_kd/best_student.pt audio.flac

# show the teacher's output next to the student's
python infer_seq.py --ckpt ckpt_seq_kd/best_student.pt --compare_teacher audio.flac

# top 5 hypotheses
python infer_seq.py --ckpt ckpt_seq_kd/best_student.pt --nbest 5 audio.flac
```

The teacher `.nemo` file is still needed at inference, because the student's decoder structure and tokenizer are built from it.

## Evaluation

After each epoch the script reports, on noisy dev audio:

- **Intent accuracy:** scenario and action both correct
- **SLU-F1:** an entity counts only if its type and text both match exactly
- **Unparseable outputs:** strings that could not be read as semantics
- **Agreement with the teacher:** identical output, and same intent

## Results

_To be filled in from the training logs._

| Model | Audio | Intent accuracy | SLU-F1 |
|---|---|---|---|
| Teacher | Clean dev | | |
| Teacher | Noisy dev (5 dB) | | |
| Student without distillation | Noisy dev (5 dB) | | |
| Student with distillation | Noisy dev (5 dB) | | |

The teacher rows come from `--eval_teacher`. For the student without distillation, set `--kd_token_weight 0 --kd_dec_weight 0 --kd_enc_weight 0 --seq_kd_weight 0`. Add `--random_decoder` to remove the teacher's decoder weights as well.

## Known limitations

- There is no script for scoring the SLURP **test** split; only dev is evaluated.
- SLU-F1 is a simplified exact-match version. Use the official SLURP scorer for numbers comparable with published work.
- Training cannot be resumed, because checkpoints do not store optimizer state.
- Training and dev use one fixed SNR per run.
- Audio is cut at 15 seconds by default during training and dev evaluation.
