import torch
from datasets import load_dataset
from torch.utils.data import Dataset

from .wikiann import load_wikiann

BC5CDR_LABELS = ["O", "B-Chemical", "B-Disease", "I-Disease", "I-Chemical"]


def load_bc5cdr(split, seed=42, cache_dir=None):
    # raw files of tner/bc5cdr, its loading script is not supported by newer versions of datasets
    name = "valid" if split == "validation" else split
    data_files = {split: f"hf://datasets/tner/bc5cdr/dataset/{name}.json"}
    dataset = load_dataset("json", data_files=data_files, split=split, cache_dir=cache_dir)
    return dataset.rename_column("tags", "ner_tags").shuffle(seed=seed), BC5CDR_LABELS


class TokenClassificationDataset(Dataset):
    def __init__(self, tokenizer, dataset_name="wikiann", split="train", languages=None, max_seq_length=160,
                 seed=42, label_all_tokens=False, cache_dir=None):
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.label_all_tokens = label_all_tokens  # else only the first subword of a word is labelled

        if dataset_name == "wikiann":
            dataset, self.label_list = load_wikiann(split, languages, seed, cache_dir)
        else:
            dataset, self.label_list = load_bc5cdr(split, seed, cache_dir)
        self.processed_examples = dataset.map(
            self._tokenize_and_align_labels, batched=True, remove_columns=dataset.column_names
        )

    def _tokenize_and_align_labels(self, examples):
        tokenized_inputs = self.tokenizer(
            examples["tokens"], truncation=True, max_length=self.max_seq_length, is_split_into_words=True
        )
        labels = []
        for i, label_indices in enumerate(examples["ner_tags"]):
            previous_word_idx = None
            label_ids = []
            for word_idx in tokenized_inputs.word_ids(batch_index=i):
                if word_idx is None:
                    label_ids.append(-100)
                elif word_idx != previous_word_idx or self.label_all_tokens:
                    label_ids.append(label_indices[word_idx])
                else:
                    label_ids.append(-100)
                previous_word_idx = word_idx
            labels.append(label_ids)

        tokenized_inputs["labels"] = labels
        return tokenized_inputs

    def __len__(self):
        return len(self.processed_examples)

    def __getitem__(self, idx):
        item = self.processed_examples[idx]
        return {k: torch.tensor(item[k]) for k in ["input_ids", "attention_mask", "labels"]}
