import evaluate
import numpy as np
from seqeval.metrics import f1_score, precision_score, recall_score


def compute_token_ner_metrics(p, label_list):
    predictions, labels = np.argmax(p.predictions, axis=2), p.label_ids

    true_labels = [[label_list[l] for l in label if l != -100] for label in labels]
    true_predictions = [
        [label_list[p] for p, l in zip(prediction, label) if l != -100]
        for prediction, label in zip(predictions, labels)
    ]
    return {
        "precision": precision_score(true_labels, true_predictions, zero_division=0),
        "recall": recall_score(true_labels, true_predictions, zero_division=0),
        "f1": f1_score(true_labels, true_predictions, zero_division=0),
    }


def parse_entity_string(entity_str):
    entities = set()
    if entity_str.strip().lower() == "none":
        return entities
    for part in entity_str.split(";"):
        entity_type, _, entity_text = part.partition(":")
        if entity_type.strip() and entity_text.strip():
            entities.add((entity_type.strip(), entity_text.strip()))
    return entities


def decode(ids, tokenizer):
    ids = np.where(ids < 0, tokenizer.pad_token_id, ids)
    return tokenizer.batch_decode(ids, skip_special_tokens=True)


def compute_seq2seq_ner_metrics(p, tokenizer):
    tp, fp, fn = 0, 0, 0
    for pred, label in zip(decode(p.predictions, tokenizer), decode(p.label_ids, tokenizer)):
        pred_entities, label_entities = parse_entity_string(pred), parse_entity_string(label)
        tp += len(pred_entities & label_entities)
        fp += len(pred_entities - label_entities)
        fn += len(label_entities - pred_entities)

    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


squad_metric = None


def compute_squad_metrics(p, tokenizer, answers):
    global squad_metric
    if squad_metric is None:
        squad_metric = evaluate.load("squad")

    predictions = [
        {"id": str(i), "prediction_text": pred.strip()} for i, pred in enumerate(decode(p.predictions, tokenizer))
    ]
    references = []
    for i, answer in enumerate(answers):
        valid_answers = [ans.strip() for ans in answer["text"] if ans.strip()] or [""]
        references.append({
            "id": str(i), "answers": {"answer_start": [0]*len(valid_answers), "text": valid_answers}
        })
    return squad_metric.compute(predictions=predictions, references=references)
