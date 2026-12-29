# Commit the demo's trained model to git

The public demo API runs on a small free server that cannot hold the training data or train a model. The saved date-only model in `models/base_personal_date_only_v2/` (1.5 MB) is therefore committed to git, and the server uses exactly those files. The model before it, in `models/base_personal_date_only/` (2.35 MB), is also kept so the change can be undone: see [0003](0003-retrain-without-unrealistic-patterns.md). Every other saved model stays out of git.

The demo checks the files' SHA-256 when it starts. The server's build also scores a set of example purchases and fails unless the results match the ones saved on the Mac that trained the model.

## Considered Options

- **Download from a GitHub Release during the build**: keeps models out of git, but each new model needs a manual upload, and code and model can drift apart.
- **Private storage**: keeps the model private, but the build would need a secret and another account.
- **Train on the server**: ruled out. The dataset is about 500 MB, and a retrained model may not be the same one.

## Consequences

- The repository is public, so the model is too. It was trained only on simulated data.
- Retraining changes tracked files. Commit a new model only on purpose, and with it update `MODEL_SHA256` in `demo_api.py` and run `scripts/check_demo_scores.py --save`.
- Each committed model adds about 0.8 MB, compressed, to the repository's history for good.
