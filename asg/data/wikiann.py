import torch
from datasets import concatenate_datasets, load_dataset
from torch.utils.data import Dataset
from tqdm import tqdm

PANX_LANGUAGES = [
    "af", "ar", "bg", "bn", "de", "el", "en", "es", "et", "eu", "fa", "fi", "fr", "he",
    "hi", "hu", "id", "it", "ja", "jv", "ka", "kk", "ko", "ml", "mr", "ms", "my", "nl",
    "pt", "ru", "sw", "ta", "te", "th", "tl", "tr", "ur", "vi", "yo", "zh"
]


def load_wikiann(split, languages=None, seed=42, cache_dir=None):
    languages = PANX_LANGUAGES if languages is None else [lang for lang in PANX_LANGUAGES if lang in languages]
    if not languages:
        raise ValueError(f"No valid languages found, choose from {PANX_LANGUAGES}.")
    all_lang_datasets = [
        load_dataset("google/xtreme", f"PAN-X.{lang}", split=split, cache_dir=cache_dir)
        for lang in tqdm(languages, desc=f"Loading languages for {split}")
    ]
    label_list = all_lang_datasets[0].features["ner_tags"].feature.names
    return concatenate_datasets(all_lang_datasets).shuffle(seed=seed), label_list


class WikiAnnSeq2SeqDataset(Dataset):
    """WikiANN (PAN-X) as sequence-to-sequence NER, e.g. "ner: Rick lives in Paris" -> "PER: Rick; LOC: Paris"."""

    def __init__(self, tokenizer, split="train", languages=None, max_source_length=160, max_target_length=48,
                 seed=42, task_prefix="ner: ", cache_dir=None):
        self.tokenizer = tokenizer
        self.max_source_length = max_source_length
        self.max_target_length = max_target_length
        self.task_prefix = task_prefix

        dataset, self.ner_tag_names = load_wikiann(split, languages, seed, cache_dir)
        self.processed_data = [
            self._convert_example_to_seq2seq_format(ex) for ex in tqdm(dataset, desc=f"Processing {split} examples")
        ]

    def _convert_example_to_seq2seq_format(self, example):
        entities = []
        current_type, current_text = None, []

        for token, tag_index in zip(example["tokens"], example["ner_tags"]):
            tag = self.ner_tag_names[tag_index]
            if tag.startswith("I-") and current_text and tag[2:] == current_type:
                current_text.append(token)
                continue
            if current_text:
                entities.append(f"{current_type}: {' '.join(current_text)}")
            current_type, current_text = (tag[2:], [token]) if tag.startswith("B-") else (None, [])
        if current_text:
            entities.append(f"{current_type}: {' '.join(current_text)}")

        return {
            "input_text": self.task_prefix + " ".join(example["tokens"]),
            "target_text": "; ".join(entities) if entities else "none",
        }

    def __len__(self):
        return len(self.processed_data)

    def __getitem__(self, idx):
        item = self.processed_data[idx]
        model_input = self.tokenizer(item["input_text"], max_length=self.max_source_length, truncation=True)
        labels = self.tokenizer(text_target=item["target_text"], max_length=self.max_target_length, truncation=True)
        return {
            "input_ids": torch.tensor(model_input["input_ids"]),
            "attention_mask": torch.tensor(model_input["attention_mask"]),
            "labels": torch.tensor(labels["input_ids"]),
        }
