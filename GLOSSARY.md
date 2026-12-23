# Snowball Fraud Detector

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
