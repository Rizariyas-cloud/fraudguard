# Threshold analysis (validation set)

## Stated assumptions
- Missed fraud costs its own Amount x 1.0
- Each alert costs 5 analyst minutes x EUR 30.0/hour = EUR 2.50
- Analyst capacity: 500 alerts per day
- Validation split represents 0.400 days of traffic

## Decision
- Chosen threshold: **0.0500** (lowest expected cost within capacity)
- Alerts per day: 315.0; recall 0.818; precision 0.643
- Expected cost per day: EUR 7,510.39 (fraud loss 6,722.87 + review 787.53)
- No-model baseline (every fraud lost): EUR 27,726.29 per day

## What would change the answer
Chosen threshold under different review costs and capacities (see threshold_sensitivity.csv):

|   cost_per_review |   capacity_per_day |   chosen_threshold |   recall |   alerts_per_day |   total_cost_per_day |
|------------------:|-------------------:|-------------------:|---------:|-----------------:|---------------------:|
|              1.25 |                250 |              0.96  | 0.757576 |          195.007 |              8104.04 |
|              1.25 |                500 |              0.05  | 0.818182 |          315.011 |              7116.63 |
|              1.25 |               1000 |              0.013 | 0.848485 |          530.019 |              6690.54 |
|              2.5  |                250 |              0.96  | 0.757576 |          195.007 |              8347.8  |
|              2.5  |                500 |              0.05  | 0.818182 |          315.011 |              7510.39 |
|              2.5  |               1000 |              0.013 | 0.848485 |          530.019 |              7353.06 |
|              5    |                250 |              0.98  | 0.727273 |          187.507 |              8833.24 |
|              5    |                500 |              0.05  | 0.818182 |          315.011 |              8297.92 |
|              5    |               1000 |              0.05  | 0.818182 |          315.011 |              8297.92 |
|             10    |                250 |              0.99  | 0.69697  |          177.506 |              9734.05 |
|             10    |                500 |              0.99  | 0.69697  |          177.506 |              9734.05 |
|             10    |               1000 |              0.99  | 0.69697  |          177.506 |              9734.05 |
