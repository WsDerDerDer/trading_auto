# TwelveData Multi-Year Market Data Bundle (SOXL + SOXX/QQQ/SPY)

- Fetched UTC: `2026-12-08T19:44:05.308371+00:00` (15m series: `2026-12-10T19:43:49.931272+00:00`)
- Timezone: `UTC` (timestamps in `ts` are UTC epoch milliseconds, strictly sorted ascending & deduplicated)

## Dataset Summary & Gap Profile

| Series | Bars | Start (UTC) | End (UTC) | Gaps >1% | Gaps >3% | P99 \|Gap%\| | Max \|Gap%\| |
|---|---:|---|---|---:|---:|---:|---:|
| `SOXL_1day` | 4213 | 2010-03-11 | 2026-12-08 | 2824 | 1132 | 13.2322% | 45.1425% |
| `SOXL_4h` | 3446 | 2020-02-10 12:00:00 | 2026-12-08 18:30:00 | 1277 | 701 | 13.497% | 45.166% |
| `SOXL_1h` | 11960 | 2020-02-10 14:00:00 | 2026-12-08 19:30:00 | 1288 | 699 | 8.3627% | 45.166% |
| `SOXL_30min` | 19997 | 2020-10-16 13:30:00 | 2026-12-08 19:30:00 | 1162 | 620 | 6.0484% | 45.166% |
| `SOXL_15min` | 44457 | 2020-02-10 14:30:00 | 2026-12-10 19:30:00 | 1328 | 702 | 4.3805% | 45.166% |
| `SOXX_1day` | 5000 | 2007-01-25 | 2026-12-08 | 1357 | 148 | 4.2661% | 15.1621% |
| `QQQ_1day` | 5000 | 2007-01-25 | 2026-12-08 | 726 | 44 | 2.8675% | 9.4572% |
| `SPY_1day` | 5000 | 2007-01-25 | 2026-12-08 | 533 | 36 | 2.7455% | 10.4485% |

## Known Coverage Mismatch (15m)

- The `15m` series was fetched later than the rest of the bundle, so it extends **two trading days further**
  (`2026-12-10 19:30` vs `2026-12-08 19:30` for `1h` / `30m`).
- Lower timeframes are unaffected. When a 15m-executed strategy needs higher-timeframe context
  (`1h` / `4h` / `1d`), the last two sessions have **no closed higher-timeframe bar** and the causal feed
  simply exposes nothing for those timestamps — there is no look-ahead, only missing context.
- To avoid that tail, either slice the 15m series to the bundle's common end
  (`ts + 900_000 <= 1796758200000`) or refresh the other series with the same fetch window.
- `15m` is not part of `strategies.soxl_data.TIMEFRAMES`; it is loaded opportunistically by
  `load_twelvedata_multiyear()` and must be requested explicitly (`bars_by_tf["15m"]`).


## Stock K-Line Gaps vs. 24/7 Perpetual Futures (Important for SL/TP)
- Equity ETF K-lines contain overnight and weekend gaps (`open[t] != close[t-1]`).
- In `exbacktest`, a stop-loss or take-profit triggered across an overnight gap fills at `bar.open` (gap-open slippage), whereas 24/7 linear perpetuals trade continuously through overnight sessions.
- Both raw CSVs and `soxl_twelvedata_multiyear_snapshot.json` preserve exact unmodified OHLCV plus a precomputed `gap_pct` column so gap-aware SL/TP logic can be tested explicitly.
