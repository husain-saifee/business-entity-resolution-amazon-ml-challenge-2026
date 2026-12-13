"""Official F_0.5 evaluation metrics for Business Entity Resolution."""


def entity_f05(true_ids, pred_ids):
    """Compute precision-weighted F_0.5 score (beta = 0.5) for one Source 1 entity."""
    true_set = set(true_ids) if true_ids else set()
    pred_set = set(pred_ids) if pred_ids else set()

    if len(true_set) == 0:
        return 1.0 if len(pred_set) == 0 else 0.0

    if len(pred_set) == 0:
        return 0.0

    tp = len(true_set & pred_set)
    if tp == 0:
        return 0.0

    precision = tp / len(pred_set)
    recall = tp / len(true_set)
    return (1.25 * precision * recall) / (0.25 * precision + recall)


def macro_f05(true_dict, pred_dict):
    """Compute Macro F_0.5 across all Source 1 entities in an evaluation split."""
    scores = [
        entity_f05(true_ids, pred_dict.get(s1_id, []))
        for s1_id, true_ids in true_dict.items()
    ]
    return sum(scores) / len(scores) if scores else 0.0
