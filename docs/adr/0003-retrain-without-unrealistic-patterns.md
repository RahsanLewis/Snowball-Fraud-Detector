# Retrain without the two most unrealistic patterns

The model from notebook 03 flagged a $9 gas purchase at a new station. In Sparkov, all gas fraud is $6 to $25 while normal gas starts at $17, and 60 training cards only ever commit fraud. The model learned both quirks. The model in use is therefore trained differently:

- The fraud-only cards (604 rows) are left out of training.
- A higher amount can never lower the score, everything else equal. This is a monotone constraint on the amount and the five features calculated from it. It removes the small gas quirk without deleting gas fraud, and similar quirks in other categories.
- Training stops, and the threshold is chosen, on validation without gas fraud and fraud-only cards.

The evidence is in `notebooks/05_retrain_without_unrealistic_patterns.ipynb`.

## Considered Options

- **Remove gas fraud and fraud-only cards**: keeps more recall (61.5% against 54.2% on validation without the two patterns). Rejected because other quirks stay: $1,000 of groceries scores lower than $300, and about 10% of $9 online grocery purchases alert.
- **Remove in-store grocery fraud as well**: recall falls to 27%.
- **Drop the amount feature**: small gas purchases still alert, through the features calculated from the amount.

## Consequences

- Recall falls, and small frauds are almost all missed. Real thieves do test cards with small charges, so this is a real loss.
- About 94% of $300 in-store grocery purchases at a merchant new to the card still alert, because all in-store grocery fraud is $237 to $398.
- The previous model stays in `models/base_personal_date_only/`, unmodified.

## Going back to the previous model

1. In `scoring.py`, point `DATE_ONLY_MODEL_DIR` at `base_personal_date_only`.
2. In `demo_api.py`, set `MODEL_SHA256` to `b409bbd936147387c0c4e1a08f30cac3f51f3c200777e9fc9ab8555cd8024fbf` for `model.json` and `548a2534cbf51ad7ea6b4b20d5828f439c0e9e1afe51a79159ca76a3810d0a89` for `details.json`.
3. Run `scripts/check_demo_scores.py --save`.
4. Expect the tests that $9 gas does not alert, and that a higher amount never lowers the score, to fail. They describe the model in use.
5. Restart the API, and deploy the demo by hand on Render.
