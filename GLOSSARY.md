# Machine Learning Fraud Detector

Flags suspicious transactions for Snowball users and explains why each one was flagged.

## Language

**Base model**:
The fraud model shared by all users, which judges a transaction on its own fields alone and knows nothing about the user who made it.
_Avoid_: Global model, XGBoost model, baseline

**Personal layer**:
The part of the system that judges a transaction against one user's own past habits. Anything that depends on a user's history belongs here, not in the base model.
_Avoid_: User model, habit model, personalisation

**Plaid-available feature**:
A model input that can be computed from the fields Plaid returns for a transaction. Only these may be used by the base model.

**Alert**:
A transaction shown to the user for review, because its score is at or above the threshold and the habit rule does not cover it, or because the large purchase rule raised it. Never on a card without enough history. An alert says a transaction was flagged, never that it is fraud.
_Avoid_: Fraud, detection, hit

**Not enough history**:
Said of a transaction on a card with no purchase on an earlier day. It is scored but never becomes an alert.
_Avoid_: New user, cold start

**Unrealistic pattern**:
A quirk of the simulated dataset that makes fraud far easier to spot than it would be in life. The two most unrealistic are gas fraud and cards that only commit fraud. Results "without the two most unrealistic patterns" leave those frauds out; other patterns remain.
_Avoid_: Realistic data, clean data

**Habit rule**:
The rule that stops an alert on a small purchase when the user has paid the same merchant similar amounts on several earlier days, on any of their cards. It runs after the model and leaves the score alone.
_Avoid_: Whitelist, trusted merchant

**Large purchase rule**:
The rule that raises an alert the model did not, on a purchase that reaches the limit for its category, merchant and channel and is far larger than the user's earlier ones, on any of their cards. It runs after the model and leaves the score alone.
_Avoid_: Outlier rule, amount limit

**Reason**:
A feature that pushed an alert's score towards fraud, or a fact the large purchase rule acted on, stated as one factual sentence about the transaction. Reasons are written by code from the feature's value, not by the LLM. One about the model's history covers a single card and says "on this card"; the large purchase rule's say "on the cards we checked".
_Avoid_: Explanation, driver, SHAP value

**Explanation layer**:
The part of the system that turns an alert's top reasons into a short plain-English message, using an LLM that is given the reasons and nothing else. Alerts raised by the large purchase rule use the template instead.
_Avoid_: LLM layer, narrator

**Demo shopper**:
The invented person whose made-up purchase history the public demo scores a visitor's purchase against. Based on no real person's purchases.
_Avoid_: Test user, sample user
