# Synthetic data dictionary

The starter file is `data/synthetic_upi_transactions.csv`. It contains 20,000 fully fictional rows.

| Column | Meaning | Used by model? |
|---|---|---|
| `transaction_id` | Synthetic event identifier | No |
| `timestamp` | Fictional UTC transaction time | Used to order the event and derive hour/day |
| `sender_id` | Synthetic payer/account key | Used only to build past behaviour and graph features; not directly fed to model |
| `receiver_id` | Synthetic payee/account key | Used only to build past behaviour and graph features; not directly fed to model |
| `amount` | Fictional transaction amount in rupees | Yes |
| `device_id` | Fictional device token | Used to derive `is_new_device`; raw value is not fed to model |
| `payment_channel` | `UPI_ID`, `QR`, or `MOBILE_NUMBER` | Encoded as `channel_code` |
| `label` | 0 = genuine, 1 = fraud in this synthetic generator | Target only; never an input feature |
| `fraud_type` | Scenario used to create a planted fraud example | No; diagnostic/teaching label only |

## Engineered columns

`train.py` creates `data/engineered_features.csv`. The main features include:

- `tx_count_1h`, `tx_count_24h`: number of earlier payments made by this sender in the preceding windows.
- `avg_amount_30d`, `amount_to_avg_ratio`: prior 30-day average amount and how the current amount compares with it.
- `minutes_since_last_tx`: time since the sender's previous transaction.
- `is_new_device`, `is_new_receiver`: whether this sender has used this device or paid this receiver before.
- `receiver_incoming_24h`, `receiver_unique_senders_24h`: recent incoming activity for the receiver.
- `receiver_known_senders`, `sender_known_receivers`: cumulative NetworkX graph connectivity before the current event.
- `graph_risk`: a simple normalised graph-context signal, not a probability of fraud.

All behavioural and graph features are computed from earlier events only. The current transaction is added to histories after its features are calculated.
