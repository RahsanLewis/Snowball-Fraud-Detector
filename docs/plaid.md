# Plaid transactions

The models were trained on card purchases, so the Plaid adapter passes on card purchases only.

## Skipped transactions

Skipped transactions get no score and no alert, and are left out of the user's history:

- **Cash withdrawals and crypto purchases.** The training data has nothing like them, so a score would be a guess. Both are real fraud routes, and a user gets no alert on them.
- **Other transfers out**: wires, payment apps, moves to savings or investment accounts.
- **Loan and card payments**, including buy now, pay later instalments, which pay off an earlier purchase.
- **Rent.** It is large and expected, so it would mostly cause false alerts.
- **Bank fees.**
- **Money in**: income, deposits, transfers in, loan disbursements.
- **Refunds and credits**: any amount of zero or below.
- **Categories Plaid adds later** under a new top-level group, until the adapter is updated.
- **A pending transaction, once its posted transaction arrives.** The posted one is scored in its place.

## Weak category matches

Plaid's categories are mapped onto the 14 in the training data, and these have no close counterpart, so their scores deserve less trust:

- **Utilities** (electricity, internet, phone, water, waste) are treated as `home`.
- **Services and government** (insurance, legal, accounting, education, postage, storage, taxes, donations) are treated as `misc`, as are tobacco, Plaid's "other" category and transactions Plaid gave no category.
- **Superstores** are treated as `shopping`, though much of that spend is groceries.
- **Convenience stores** are treated as `grocery`.
- **Liquor stores and vending machines** are treated as `food_dining`.
- **Parking, tolls, transit, taxis, bike hire and car repairs** are treated as `gas_transport`, alongside fuel.
- **Music, TV and video game charges** are treated as `entertainment`, though most are online subscriptions.
- **Purchases with no usable payment channel** are treated as in store, except at online marketplaces.
