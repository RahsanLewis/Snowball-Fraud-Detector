# Alert rules

Three rules run after the model and can change whether a purchase alerts. None of them changes the score.

## No alerts on a card's first day

A purchase on a card (a Plaid `account_id`) with no purchase on an earlier day is scored but never alerted on, and `/score` marks it `not_enough_history`. In the dataset, every fraud with no history is on a card that only ever commits fraud, which is a simulator artefact. The previous model learned from those cards that no history means fraud: with no rule, 58% of ordinary validation purchases would alert if they were a card's first (at notebook 05's threshold for it). They are now left out of training, and that falls to 0%. The rule is kept as a safeguard, because the dataset cannot show how real new cards behave.

- **Blind spot: real fraud on a card's first day gets no alert**, however high its score. This covers every purchase that day, and applies to each account separately, even if the user's other accounts have long histories. Skipped transactions do not count as history.
- **Sending only new transactions silences alerts.** History comes from the request alone, so a request without earlier purchases makes every account look new.
- **Cost on validation:** 3 frauds missed, all on fraud-only cards. No false alert is removed there, because the validation data has no normal card with an empty history.
- Results in notebooks 02 to 04 and in the saved models' details are measured without this rule or the two rules below. Notebook 05's are measured with all three.

## No alerts on a user's habits

The previous model flagged nearly every small gas station purchase, and a long record of buying lunch there did not lower the score. The model in use does not, so on validation this rule now stops 1 false alert and no correct one. It is kept as a safeguard for real cards. A purchase that would have alerted does not when:

- it is $100 or less,
- Plaid gave a `merchant_name`, and
- the user paid that same merchant on at least 3 earlier days, on any of their cards in the request, at amounts within 50% of this one.

Visits at other amounts, such as fuel at the same station, neither count nor cancel the habit. What this costs:

- **The first visits still alert**, until there are 3 earlier days. A purchase whose merchant Plaid did not name always can.
- **Blind spot: fraud repeated at one merchant goes quiet from the fourth day.** Earlier visits count even if they alerted, because the API is not told which purchases were confirmed as fraud.
- **Blind spot: a stolen card used where the user often shops, for a usual amount of $100 or less, gets no alert.** Broad names such as online marketplaces make this likelier.
- **Its cost may be understated.** The $100 limit was chosen after seeing validation results, each simulated user has one card so counting across cards is untested there, and simulated fraud does not imitate habits.

## Alerts on unusually large purchases

The model never lowers a score because the amount is higher, but it still ignores some odd combinations: $439 of gas bought online scores 0.15 for the demo shopper, well below the threshold of 0.48. So a purchase the model did not flag still alerts when all of these hold:

- it is at or above the limit for its category, merchant and channel, in the table below,
- it is at least twice the user's largest earlier purchase in that category; with none there, this check is skipped,
- it is at least twice the user's largest earlier purchase in any category; this check is skipped for a new merchant with an unusual channel, and
- the user's first purchase was at least 60 days before.

| Category | Usual channel | Merchant used before | New merchant | New merchant, unusual channel |
|---|---|---|---|---|
| Fuel | in store | $200 | $150 | $75 |
| Groceries | in store | $500 | $300 | $200 |
| Food and dining | in store | $400 | $250 | $150 |
| Personal care | in store | $400 | $250 | $150 |
| Health and fitness | in store | $600 | $400 | $250 |
| Entertainment | either | $500 | $300 | - |
| Kids and pets | either | $500 | $300 | - |
| Misc | either | $750 | $400 | - |
| Shopping | either | $1,000 | $500 | - |
| Home | either | $1,500 | $800 | - |
| Travel | online | $2,000 | $1,000 | $800 |

The limits are set in one place, `PURCHASE_LIMITS` in `scoring.py`.

- "Earlier" means on an earlier day, on any card in the request. The score is unchanged, and the first-day rule still wins.
- Online and in-store purchases of a category share one row and one largest purchase.
- Only purchases Plaid calls `TRANSPORTATION_GAS` are fuel. Parking, tolls, transit, taxis and car repairs use the Misc row, for limits and history.
- A merchant Plaid did not name is not treated as new, so the "used before" limit applies. A channel Plaid did not give is not treated as unusual.

**On Sparkov the rule only costs.** `scripts/measure_large_purchase_rule.py` compares it on validation (80 days, 908 normal users, 1,133 frauds) with the flat rule it replaced, which was $500 or more at a new merchant:

| | No rule | Flat $500 (before) | Per category (now) |
|---|---|---|---|
| Frauds caught | 548 | 548 | 548 |
| False alerts | 53 | 59 | 82 |
| Precision | 91.2% | 90.3% | 87.0% |
| Recall | 48.4% | 48.4% | 48.4% |
| False alerts per user | 0.058 | 0.065 | 0.090 |
| Added false alerts per user in the year after the wait | 0 | 0.33 | 0.44 |

- That is 23 more false alerts than the flat rule, 15 on travel and 8 on shopping, and no extra fraud caught.
- The last row covers each normal user's first year after the 60-day wait, partly on data the model was trained on.
- Without the check against any category, the rule would add more than twice as many false alerts, and 1.12 per user in that year (measured with the previous model). It was rejected for going over the agreed limit of 0.5.
- These results were seen before the rule was settled, so they are not an unbiased estimate.

**What Sparkov cannot test:**

- **Unusual channels.** It records a channel only for groceries, shopping and misc, and none of its purchases met the unusual channel limit. That limit, including the $439 gas case, is covered by unit tests only.
- **Fuel apart from other transport**, which are one category there. All of it was judged as fuel.
- **Missing merchant names, unknown channels and several cards per user.** It has none.
- **Whether real fraud is caught.** Its fraud amounts are simulated. The rule is a safety net for cases the dataset does not contain.

What it misses:

- **Most purchases by users who already made a large one.** One big purchase in any category, even an earlier fraud, raises the bar for good, so the lower limits matter mainly to users whose largest purchase is small. Only a new merchant with an unusual channel escapes this.
- **The first 60 days**, and the first day of any new card.

A merchant whose name changes looks new. First big travel bookings are the likeliest false alerts.
