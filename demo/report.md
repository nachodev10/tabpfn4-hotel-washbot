# WashBot report (ensemble: Autofit + TabPFN-4 no-calendar + TabPFN-4 trend/group)

5647 bookings on the books, **2434 expected to cancel** (43.1%). Overbooking advice at a 10% walk risk per hotel-night.

## The three views

| View | Expected cancellations | Share |
|---|---:|---:|
| Autofit pipeline | 2447 | 43.3% |
| TabPFN-4, no calendar columns | 2362 | 41.8% |
| TabPFN-4, trend + group features | 2492 | 44.1% |
| **WashBot (equal-weight mean)** | **2434** | **43.1%** |

## Next 14 arrival days

| hotel_name   | arrival_date   |   on_books |   expected_cancellations |   overbook_by |
|:-------------|:---------------|-----------:|-------------------------:|--------------:|
| City Hotel   | 2017-06-01     |        151 |                     80.9 |            75 |
| City Hotel   | 2017-06-02     |        170 |                     84.5 |            78 |
| City Hotel   | 2017-06-03     |        127 |                     55.5 |            50 |
| City Hotel   | 2017-06-04     |         99 |                     43.3 |            38 |
| City Hotel   | 2017-06-05     |        132 |                     43.7 |            37 |
| City Hotel   | 2017-06-06     |        100 |                     38.2 |            32 |
| City Hotel   | 2017-06-07     |        109 |                     56.5 |            51 |
| City Hotel   | 2017-06-08     |        270 |                    189.3 |           182 |
| City Hotel   | 2017-06-09     |        167 |                     95.1 |            88 |
| City Hotel   | 2017-06-10     |         69 |                     23.2 |            18 |
| City Hotel   | 2017-06-11     |        147 |                     56.7 |            50 |
| City Hotel   | 2017-06-12     |        134 |                     63.3 |            57 |
| City Hotel   | 2017-06-13     |         77 |                     28.8 |            24 |
| City Hotel   | 2017-06-14     |        111 |                     50.5 |            45 |
| Resort Hotel | 2017-06-01     |         77 |                     16.9 |            13 |
| Resort Hotel | 2017-06-02     |         84 |                     27.3 |            22 |
| Resort Hotel | 2017-06-03     |         96 |                     54.6 |            50 |
| Resort Hotel | 2017-06-04     |         47 |                     11.6 |             8 |
| Resort Hotel | 2017-06-05     |         42 |                     14.5 |            11 |
| Resort Hotel | 2017-06-06     |         38 |                      9.4 |             6 |
| Resort Hotel | 2017-06-07     |         39 |                      9.9 |             6 |
| Resort Hotel | 2017-06-08     |         67 |                     28.2 |            25 |
| Resort Hotel | 2017-06-09     |         56 |                     14.5 |            11 |
| Resort Hotel | 2017-06-10     |         69 |                     18.4 |            14 |
| Resort Hotel | 2017-06-11     |         69 |                     12.8 |             8 |
| Resort Hotel | 2017-06-12     |         46 |                     10.6 |             7 |
| Resort Hotel | 2017-06-13     |         43 |                     13.2 |             9 |
| Resort Hotel | 2017-06-14     |         48 |                     14.1 |            10 |

## Call list: where the most rooms are at risk

Bookings at 50%+ cancel risk, biggest expected loss first. Identical bookings from the same block are one line; `rooms` says how many. Call the agent, or ask for a deposit.

| hotel_name   | arrival    |   lead_time |   adr | market_segment   | deposit_type   | agent   |   rooms |   p_cancel |   expected |
|:-------------|:-----------|------------:|------:|:-----------------|:---------------|:--------|--------:|-----------:|-----------:|
| City Hotel   | 2017-06-08 |         169 |   170 | Offline TA/TO    | Non Refund     | 19      |      79 |       1    |       78.8 |
| City Hotel   | 2017-06-17 |         150 |   120 | Offline TA/TO    | Non Refund     | none    |      69 |       1    |       68.7 |
| City Hotel   | 2017-06-21 |         153 |   110 | Corporate        | Non Refund     | none    |      33 |       0.99 |       32.7 |
| City Hotel   | 2017-06-08 |         183 |   120 | Offline TA/TO    | Non Refund     | 86      |      29 |       1    |       28.9 |
| City Hotel   | 2017-06-27 |         141 |   130 | Groups           | Non Refund     | none    |      29 |       1    |       28.9 |
| City Hotel   | 2017-06-19 |         210 |   130 | Offline TA/TO    | Non Refund     | 154     |      28 |       1    |       27.9 |
| City Hotel   | 2017-06-23 |         233 |   105 | Groups           | Non Refund     | 20      |      27 |       1    |       27   |
| City Hotel   | 2017-06-16 |         226 |   105 | Offline TA/TO    | Non Refund     | 20      |      27 |       1    |       27   |
| City Hotel   | 2017-06-09 |         219 |   105 | Offline TA/TO    | Non Refund     | 20      |      27 |       1    |       27   |
| City Hotel   | 2017-06-28 |         368 |    90 | Groups           | Non Refund     | 229     |      26 |       1    |       26   |
| City Hotel   | 2017-06-14 |         201 |   110 | Groups           | Non Refund     | none    |      24 |       1    |       24   |
| City Hotel   | 2017-06-28 |         215 |   110 | Groups           | Non Refund     | none    |      24 |       1    |       24   |
| City Hotel   | 2017-06-26 |         213 |   115 | Groups           | Non Refund     | 323     |      24 |       1    |       23.9 |
| City Hotel   | 2017-06-12 |         139 |   110 | Offline TA/TO    | Non Refund     | 20      |      23 |       1    |       22.9 |
| City Hotel   | 2017-06-07 |         134 |   110 | Offline TA/TO    | Non Refund     | 20      |      23 |       1    |       22.9 |
| Resort Hotel | 2017-06-03 |         323 |    72 | Groups           | Non Refund     | none    |      20 |       1    |       20   |
| City Hotel   | 2017-06-08 |         181 |   100 | Groups           | Non Refund     | 58      |      19 |       1    |       19   |
| City Hotel   | 2017-06-01 |         174 |   100 | Groups           | Non Refund     | 58      |      19 |       1    |       19   |
| City Hotel   | 2017-06-01 |         174 |   110 | Groups           | Non Refund     | 1       |      19 |       1    |       19   |
| City Hotel   | 2017-06-11 |         173 |   140 | Groups           | Non Refund     | none    |      19 |       1    |       19   |
