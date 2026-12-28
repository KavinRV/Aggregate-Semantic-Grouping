from datasets import DatasetDict, load_dataset


def load_xnli(tokenizer, zero_shot=False, max_seq_length=160, num_proc=None, cache_dir=None):
    """Every (premise, hypothesis) pair in all the 15 languages.
    zero_shot: train on English, validate and test on the other 14 languages."""

    def tokenize(batch, languages):
        premises, hypotheses, labels = [], [], []
        for premise, hypothesis, label in zip(batch["premise"], batch["hypothesis"], batch["label"]):
            for lang, translation in zip(hypothesis["language"], hypothesis["translation"]):
                if languages == "all" or (lang == "en") == (languages == "en"):
                    premises.append(premise[lang])
                    hypotheses.append(translation)
                    labels.append(label)
        encoded = tokenizer(premises, hypotheses, truncation=True, max_length=max_seq_length)
        return {**encoded, "labels": labels}

    xnli = load_dataset("facebook/xnli", "all_languages", cache_dir=cache_dir)
    dataset = DatasetDict()
    for split in xnli:
        languages = "all" if not zero_shot else ("en" if split == "train" else "not_en")
        dataset[split] = xnli[split].map(
            tokenize, batched=True, num_proc=num_proc, fn_kwargs={"languages": languages},
            remove_columns=xnli[split].column_names
        )
    dataset.set_format("torch")
    return dataset
