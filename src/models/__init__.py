from .cnn_lstm import CNNLSTMModel
from .report_model import ViTReportModel


def build_model(kind: str, cfg: dict, vocab_size: int, n_labels: int, img_size: int, seq_len: int):
    """kind: 'vit' (core model) or 'cnn_lstm' (baseline)."""
    if kind == "vit":
        dec = dict(cfg["decoder"])
        m = cfg["model"]
        return ViTReportModel(vocab_size, n_labels, img_size, seq_len, cfg["vit"], dec,
                              aux_head=m["aux_head"], cond_token=m["cond_token"],
                              cond_hard=m.get("cond_hard", False), cond_gt_prob=m.get("cond_gt_prob", 0.0))
    if kind == "cnn_lstm":
        return CNNLSTMModel(vocab_size, n_labels, img_size, seq_len, cfg["cnn_lstm"],
                            aux_head=cfg["cnn_lstm"].get("aux_head", False))
    raise ValueError(f"unknown model kind: {kind}")
