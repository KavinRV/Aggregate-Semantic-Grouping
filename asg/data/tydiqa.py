from datasets import load_dataset
from torch.utils.data import Dataset


class TyDiQADataset(Dataset):
    def __init__(self, tokenizer, split="train", max_input_length=512, max_target_length=48, cache_dir=None):
        self.dataset = load_dataset(
            "google-research-datasets/tydiqa", name="secondary_task", split=split, cache_dir=cache_dir
        )
        self.tokenizer = tokenizer
        self.max_input_length = max_input_length
        self.max_target_length = max_target_length

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        example = self.dataset[idx]
        answers = example["answers"]["text"]
        answer = answers[0] if answers else ""

        input_enc = self.tokenizer(
            f"question: {example['question']} context: {example['context']}",
            truncation=True, padding="max_length", max_length=self.max_input_length, return_tensors="pt"
        )
        target_enc = self.tokenizer(
            answer, truncation=True, padding="max_length", max_length=self.max_target_length, return_tensors="pt"
        )
        labels = target_enc.input_ids.squeeze()
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            "input_ids": input_enc.input_ids.squeeze(),
            "attention_mask": input_enc.attention_mask.squeeze(),
            "labels": labels,
        }
