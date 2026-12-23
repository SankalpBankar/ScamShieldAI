# Message detection — Phase 03

- `train_distilbert.py`: fine-tunes `distilbert-base-uncased` using the Phase 02 split CSVs.
- `predict_message.py`: runs a single message through the saved model.
- `model_output/`: created automatically when training succeeds; do not commit large model files to Git.

Labels: `0 = LEGITIMATE`, `1 = SCAM`.

The initial sample dataset is intentionally tiny and synthetic. Training with `--allow-tiny-dataset` is only a smoke test to verify that the training pipeline runs. It does not produce a reliable detector.
