# Stage 2 v3, A-E on the test set (400 episodes x 3 training seeds)

## audited: C0 64.2 %, C1 61.0 %, C2 63.2 %, C3 96.5 %, C4 98.8 %; best C4

| Combination (base) | Seed 1 | Seed 2 | Seed 3 | Pooled (95 % CI) | Only policy / only base, p | Only policy / only C4, p | Beats C4 |
|---|---|---|---|---|---|---|---|
| A (C0) | 98.5 % | 99.2 % | 99.8 % | 1190/1200 = 99.2 % (98.5-99.5) | 420 / 1, p = 1.6e-124 | 15 / 10, p = 0.42 | no |
| B (C4) | 98.2 % | 99.5 % | 99.2 % | 1188/1200 = 99.0 % (98.3-99.4) | 8 / 5, p = 0.58 | 8 / 5, p = 0.58 | no |
| C (C3) | 96.2 % | 96.8 % | 96.2 % | 1157/1200 = 96.4 % (95.2-97.3) | 12 / 13, p = 1 | 12 / 40, p = 0.00013 | no |
| D (C1) | 96.0 % | 94.2 % | 89.2 % | 1118/1200 = 93.2 % (91.6-94.5) | 388 / 2, p = 6e-113 | 13 / 80, p = 6.2e-13 | no |
| E (C0) | 87.0 % | 90.8 % | 97.8 % | 1102/1200 = 91.8 % (90.1-93.3) | 383 / 52, p = 2.1e-63 | 15 / 98, p = 4.1e-16 | no |

## stored: C0 59.2 %, C1 62.7 %, C2 62.0 %, C3 91.0 %, C4 87.2 %; best C3

| Combination (base) | Seed 1 | Seed 2 | Seed 3 | Pooled (95 % CI) | Only policy / only base, p | Only policy / only C3, p | Beats C3 |
|---|---|---|---|---|---|---|---|
| A (C0) | 89.0 % | 93.8 % | 89.5 % | 1089/1200 = 90.8 % (89.0-92.3) | 430 / 52, p = 4.3e-75 | 66 / 69, p = 0.86 | no |
| B (C4) | 86.0 % | 86.2 % | 88.0 % | 1041/1200 = 86.8 % (84.7-88.6) | 21 / 27, p = 0.47 | 57 / 108, p = 8.8e-05 | no |
| C (C3) | 91.8 % | 90.2 % | 91.8 % | 1095/1200 = 91.2 % (89.5-92.7) | 28 / 25, p = 0.78 | 28 / 25, p = 0.78 | no |
| D (C1) | 86.5 % | 89.5 % | 83.2 % | 1037/1200 = 86.4 % (84.4-88.2) | 349 / 65, p = 4.4e-48 | 48 / 103, p = 9e-06 | no |
| E (C0) | 83.2 % | 86.8 % | 90.8 % | 1043/1200 = 86.9 % (84.9-88.7) | 407 / 75, p = 3.1e-56 | 81 / 130, p = 0.00091 | no |

## strict: C0 47.0 %, C1 44.0 %, C2 43.8 %, C3 72.8 %, C4 82.5 %; best C4

| Combination (base) | Seed 1 | Seed 2 | Seed 3 | Pooled (95 % CI) | Only policy / only base, p | Only policy / only C4, p | Beats C4 |
|---|---|---|---|---|---|---|---|
| A (C0) | 78.0 % | 77.5 % | 77.2 % | 931/1200 = 77.6 % (75.1-79.9) | 415 / 48, p = 5.4e-74 | 90 / 149, p = 0.00016 | no |
| B (C4) | 79.5 % | 83.0 % | 84.0 % | 986/1200 = 82.2 % (79.9-84.2) | 18 / 22, p = 0.64 | 18 / 22, p = 0.64 | no |
| C (C3) | 73.2 % | 74.0 % | 73.8 % | 884/1200 = 73.7 % (71.1-76.1) | 54 / 43, p = 0.31 | 87 / 193, p = 2.1e-10 | no |
| D (C1) | 65.8 % | 69.8 % | 60.8 % | 785/1200 = 65.4 % (62.7-68.1) | 316 / 59, p = 1.4e-43 | 81 / 286, p = 6.2e-28 | no |
| E (C0) | 75.2 % | 77.8 % | 70.8 % | 895/1200 = 74.6 % (72.0-77.0) | 426 / 95, p = 4.9e-51 | 106 / 201, p = 6.4e-08 | no |

## Audited success over the 243 threshold settings

| | Default | Lowest | Highest | Settings above C4 |
|---|---|---|---|---|
| C0 | 64.2 % | 58.2 % | 64.8 % | 0/243 |
| C1 | 61.0 % | 53.0 % | 64.8 % | 0/243 |
| C2 | 63.2 % | 56.0 % | 65.0 % | 0/243 |
| C3 | 96.5 % | 78.0 % | 97.8 % | 81/243 |
| C4 | 98.8 % | 69.2 % | 99.8 % |  |
| A | 99.2 % | 89.7 % | 99.2 % | 162/243 |
| B | 99.0 % | 69.2 % | 99.8 % | 144/243 |
| C | 96.4 % | 80.2 % | 97.8 % | 81/243 |
| D | 93.2 % | 82.2 % | 94.5 % | 81/243 |
| E | 91.8 % | 65.2 % | 93.1 % | 0/243 |

## Audited success by the depth threshold (the others at their defaults)

| | 1.25 mm | 1.5 mm | 2 mm |
|---|---|---|---|
| C0 | 59.2 % | 64.2 % | 64.5 % |
| C1 | 55.0 % | 61.0 % | 62.7 % |
| C2 | 58.8 % | 63.2 % | 63.7 % |
| C3 | 80.0 % | 96.5 % | 97.8 % |
| C4 | 69.2 % | 98.8 % | 99.8 % |
| A | 89.8 % | 99.2 % | 99.2 % |
| B | 69.6 % | 99.0 % | 99.8 % |
| C | 82.0 % | 96.4 % | 97.7 % |
| D | 83.7 % | 93.2 % | 94.1 % |
| E | 66.0 % | 91.8 % | 92.6 % |

Depth 1.25 mm, only policy / only C3 (best controller): A 169 / 51 (p = 5.8e-16), B 83 / 208 (p = 1.5e-13), C 52 / 28 (p = 0.0097), D 125 / 81 (p = 0.0026), E 112 / 280 (p = 1e-17)

Depth 1.5 mm, only policy / only C4 (best controller): A 15 / 10 (p = 0.42), B 8 / 5 (p = 0.58), C 12 / 40 (p = 0.00013), D 13 / 80 (p = 6.2e-13), E 15 / 98 (p = 4.1e-16)

Depth 2 mm, only policy / only C4 (best controller): A 3 / 10 (p = 0.092), B 1 / 1 (p = 1), C 0 / 25 (p = 6e-08), D 1 / 69 (p = 1.2e-19), E 3 / 89 (p = 5.2e-23)

## Episodes where the audited and stored success disagree

| Run | Audited only | of which anchor through | Stored only | Checks that differ (audited only) | Checks that differ (stored only) | Ended early |
|---|---|---|---|---|---|---|
| controller C0 | 22 | 18 | 2 | clamped 18, scooped 4 | scooped 1, none 1 | 0 |
| controller C1 | 12 | 10 | 19 | clamped 11, scooped 1 | scooped 12, none 7 | 0 |
| controller C2 | 14 | 14 | 9 | clamped 14 | scooped 7, none 2 | 0 |
| controller C3 | 27 | 21 | 5 | clamped 21, scooped 6 | none 4, scooped 1 | 0 |
| controller C4 | 50 | 23 | 4 | scooped 32, clamped 12, scooped+clamped 6 | none 4 | 0 |
| A1 | 38 | 31 | 0 | clamped 26, scooped 12 |  | 0 |
| A2 | 22 | 15 | 0 | clamped 19, scooped 2, scooped+clamped 1 |  | 0 |
| A3 | 41 | 33 | 0 | clamped 16, scooped 13, scooped+clamped 11, clamped+lifted 1 |  | 0 |
| B1 | 55 | 28 | 6 | scooped 31, clamped 15, scooped+clamped 9 | none 6 | 0 |
| B2 | 54 | 24 | 1 | scooped 38, clamped 9, scooped+clamped 7 | scooped 1 | 0 |
| B3 | 48 | 22 | 3 | scooped 31, clamped 12, scooped+clamped 5 | none 3 | 0 |
| C1 | 25 | 19 | 7 | clamped 19, scooped 6 | none 6, scooped 1 | 0 |
| C2 | 30 | 26 | 4 | clamped 26, scooped 4 | none 4 | 0 |
| C3 | 23 | 19 | 5 | clamped 19, scooped 4 | none 4, scooped 1 | 0 |
| D1 | 42 | 36 | 4 | clamped 28, scooped 12, scooped+clamped 2 | scooped 3, none 1 | 0 |
| D2 | 27 | 20 | 8 | clamped 20, scooped 7 | none 5, scooped 3 | 0 |
| D3 | 30 | 27 | 6 | clamped 24, scooped 5, scooped+clamped+lifted 1 | scooped 3, none 3 | 0 |
| E1 | 22 | 14 | 7 | clamped 16, scooped 5, scooped+clamped 1 | lifted 6, none 1 | 16 |
| E2 | 17 | 14 | 1 | clamped 16, scooped 1 | none 1 | 5 |
| E3 | 34 | 23 | 6 | clamped 24, scooped 7, clamped+lifted 2, scooped+clamped 1 | none 6 | 0 |
