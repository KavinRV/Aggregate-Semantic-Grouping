# Aggregate Semantic Grouping (ASG)

Code for the paper **[Breaking Token Into Concepts: Exploring Extreme Compression in Token Representation Via Compositional Shared Semantics](https://aclanthology.org/2025.findings-emnlp.1319/)** (Findings of EMNLP 2025) [[arXiv]](https://arxiv.org/abs/2509.17737).

Instead of one unique vector per token, ASG represents a token as a sequence of `m` shared *Concept Vectors*. Product Quantization splits the token embeddings into `m` segments and clusters each segment into `k` centroids, so a `V x D` embedding becomes `m` codebooks of size `k x D/m`, i.e. `k/V` of the original parameters. For mT5, the output embedding (`lm_head`) is compressed in the same way.

## Setup

```bash
git clone https://github.com/KavinRV/Aggregate-Semantic-Grouping.git
cd Aggregate-Semantic-Grouping
conda create -n asg python=3.12 -y && conda activate asg
pip install -r requirements.txt
```

`requirements.txt` pins the versions used for the paper. Models and datasets are downloaded from the Hugging Face Hub, nothing has to be prepared by hand. WikiANN is loaded as 40 separate datasets, so log in with `huggingface-cli login` if the Hub limits your requests.

The token embeddings are clustered on the GPU with `faiss-gpu-cu12`, which takes at most a few minutes. On platforms without it, `faiss-cpu` is installed instead. It gives equally good codebooks, but clustering for the SG baseline then takes hours.

## Structure

```
asg/
  pq_faiss.py       Product Quantization with faiss k-means, separate or shared codebooks
  embedding.py      token embedding -> Concept Vectors + mapping of tokens to ConceptIDs
  bert_model.py     mBERT / BERT / BioBERT with ASG
  xlmr_model.py     XLM-R with ASG
  t5_model.py       mT5 with ASG on the input and the output embedding
  build_model.py    replaces the embeddings of a pretrained model
  metrics.py        NER and QA metrics
  data/             XNLI, WikiANN (PAN-X), TyDiQA GoldP and BC5CDR
train_xnli.py           XNLI, mBERT and XLM-R
train_ner.py            WikiANN and BC5CDR, encoder models
train_wikiann_mt5.py    WikiANN, mT5
train_tydiqa.py         TyDiQA, mT5
inspect_clusters.py     tokens that share Concept Vectors
scripts/                commands for every table in the paper
```

## Usage

All the training scripts share the same ASG arguments. Without them the original model is trained.

| Argument | |
|---|---|
| `--num_subspaces` | number of segments `m`, `1` gives the Semantic Grouping (SG) baseline |
| `--num_clusters` | number of centroids `k` per codebook |
| `--percent` | alternative to `--num_clusters`, `k` as a percentage of the vocabulary (rounded to a power of 2 when `m > 1`) |
| `--shared` | one codebook shared by all the segments instead of one per segment |
| `--metric` | `l2`, `cos` or `dot` |
| `--freeze_embedding` | keep the Concept Vectors of the input embedding fixed |

For example, mBERT with ASG (k=512, m=48) on WikiANN:

```bash
python train_ner.py --dataset wikiann --label_all_tokens --num_subspaces 48 --num_clusters 512 --metric cos
```

Codebooks are computed once and cached in `./codebooks`. Test scores are written to `<output_dir>/test_results.json` (`eval_results.json` for TyDiQA). Add `--wandb` to log to Weights & Biases.

To use ASG in your own code:

```python
from argparse import ArgumentParser
from transformers import AutoModelForTokenClassification, AutoTokenizer
from asg import add_asg_args, build_gst_model

parser = ArgumentParser()
add_asg_args(parser)
args = parser.parse_args(["--num_subspaces", "48", "--num_clusters", "512"])
args.model_name, args.cache_dir = "google-bert/bert-base-multilingual-cased", None

tokenizer = AutoTokenizer.from_pretrained(args.model_name)
model = AutoModelForTokenClassification.from_pretrained(args.model_name, num_labels=7)
model = build_gst_model(model, tokenizer, args)
```

## Reproducing the paper

Each script has one command per row of the table, so single rows can be run on their own. Run them from the root of the repository, e.g. `bash scripts/table3_bert_bc5cdr.sh`.

### Table 1: encoder models

`scripts/table1_xnli.sh`, `scripts/table1_wikiann.sh`, `scripts/table1_xnli_zero_shot.sh`, `scripts/table1_wikiann_zero_shot.sh`

| Model | Embedding | Model size | XNLI Acc / F1 | WikiANN F1 | Zero-shot XNLI Acc | Zero-shot WikiANN F1 |
|---|---|---|---|---|---|---|
| mBERT | 100% | 100% | 75.46 / 74.79 | 89.74 | 64.86 | 58.58 |
| + SG | 40% | 68.95% | 72.43 / 71.88 | 86.69 | 60.64 | 52.35 |
| + ASG (k=512, m=48) | 0.50% | 48.65% | 73.51 / 72.84 | 88.11 | 61.30 | 55.71 |
| XLM-R | 100% | 100% | 77.98 / 77.28 | 88.37 | 71.94 | 58.74 |
| + SG | 40% | 58.48% | 74.56 / 73.96 | 84.57 | 65.83 | 51.48 |
| + ASG (k=1024, m=48) | 0.40% | 31.08% | 77.06 / 76.39 | 86.53 | 68.05 | 54.46 |

### Table 2: mT5-small

`scripts/table2_tydiqa.sh`, `scripts/table2_wikiann.sh`, `scripts/table2_wikiann_zero_shot.sh`

| Codebook | k | m | Embedding | Model size | TyDiQA F1 / EM | WikiANN F1 | Zero-shot WikiANN F1 |
|---|---|---|---|---|---|---|---|
| - | - | - | 100% | 100% | 70.74 / 56.20 | 84.21 | 50.75 |
| Separate | 1024 | 32 | 0.45% | 15.06% | 60.67 / 46.15 | 79.85 | 25.84 |
| Separate | 2048 | 32 | 0.85% | 15.41% | 63.81 / 49.06 | 80.93 | 29.85 |
| Separate | 8192 | 32 | 3.32% | 17.51% | 66.22 / 51.71 | 82.19 | 33.51 |
| Separate | 1024 | 64 | 0.45% | 15.06% | 69.96 / 55.53 | 83.18 | 44.02 |
| Shared | 16384 | 32 | 0.25% | 14.89% | 66.50 / 51.90 | 81.65 | 34.01 |
| Shared | 32768 | 32 | 0.45% | 15.06% | 67.00 / 53.06 | 82.04 | 37.01 |
| Shared | 32768 | 64 | 0.25% | 14.89% | 70.81 / 56.51 | 84.19 | 47.23 |

### Tables 3 and 4: BC5CDR

`scripts/table3_bert_bc5cdr.sh`, `scripts/table4_biobert_bc5cdr.sh`

| F1 | Base | SG | ASG (k=128, m=48) | ASG (k=512, m=48) |
|---|---|---|---|---|
| BERT-base, paper | 85.58 | 81.57 | 83.90 | 85.24 |
| BERT-base, this code | 85.76 | 82.19 | 84.46 | 84.99 |
| BioBERT, paper | 89.48 | 86.71 | 87.78 | 88.93 |
| BioBERT, this code | 89.51 | 86.55 | 87.27 | 88.57 |

"This code" is one run of the released scripts.

### Training settings

The paper lists the main hyperparameters. The rest below comes from the original code and run logs, and is what `scripts/` uses.

| Experiment | Epochs | Batch size | Learning rate | Metric | Input codebook | Time per run |
|---|---|---|---|---|---|---|
| XNLI, encoders | 2 (zero-shot: 5) | 64 | 5e-6 | l2 | frozen | 16-23 h |
| WikiANN, encoders | 2 (zero-shot: 5) | 128 | 5e-5 | cos | trained | 3-4 h (zero-shot: 35 min) |
| WikiANN, mT5 | 3 (zero-shot: 7) | 128 | 1e-3 | l2 | frozen | 5-7 h (zero-shot: 1.5 h) |
| TyDiQA, mT5 | 5 | 256 | 1e-3 | l2 | frozen | 1.2 h |
| BC5CDR | 10 | 128 | 1e-4 | l2, cos for BioBERT k=512 | trained | 5-10 min |

The `lm_head` codebook of mT5 is always trained. The batch size is the effective one: when the GPU batch is smaller, gradients are accumulated (`--effective_batch_size`). It is 256 for TyDiQA because the original run used two GPUs. Times are from the original logs, on one or two Nvidia L40 GPUs.

### Notes

- **Codebooks.** k-means is seeded and the tokens are sorted first, so on the same machine the codebooks are the same in every run. The mT5 codebooks come out almost the same as the ones used in the paper (about 88 to 98% of the ConceptIDs are identical, the rest is floating point rounding). For the encoder models, and for the `lm_head` of mT5 with k=32768 and m=64, the fast tokenizers returned the vocabulary in a random order in the original runs, so those codebooks cannot be regenerated. Expect small differences from the paper.
- **Zero-shot.** Models are trained on English only. XNLI is validated and tested on the other 14 languages. WikiANN is tested on all the 40 languages of PAN-X, English included.
- **TyDiQA.** The paper reports the last evaluation during training. `eval_results.json` has the scores of the final model, which is trained for a few more steps.
- **XNLI.** `test_results.json` has the best validation scores, and the test scores of both the last model and the best model on the validation set.
- **Figure 2.** `scripts/figure2_clusters.sh` prints the tokens grouped with "father". The figure used finer clusters than the models in Table 1. The words change with the codebook, so expect similar groups and not the same lists.

## Citation

```bibtex
@inproceedings{v-goyal-2025-breaking,
    title = "Breaking Token Into Concepts: Exploring Extreme Compression in Token Representation Via Compositional Shared Semantics",
    author = "V, Kavin R  and
      Goyal, Pawan",
    editor = "Christodoulopoulos, Christos  and
      Chakraborty, Tanmoy  and
      Rose, Carolyn  and
      Peng, Violet",
    booktitle = "Findings of the {A}ssociation for {C}omputational {L}inguistics: {EMNLP} 2025",
    month = nov,
    year = "2025",
    address = "Suzhou, China",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2025.findings-emnlp.1319/",
    doi = "10.18653/v1/2025.findings-emnlp.1319",
    pages = "24296--24304",
    ISBN = "979-8-89176-335-7"
}
```

## License

Released under the [MIT License](LICENSE). `asg/pq_faiss.py` is adapted from [nanopq](https://github.com/matsui528/nanopq), also under the MIT License ([licenses/nanopq.txt](licenses/nanopq.txt)).
