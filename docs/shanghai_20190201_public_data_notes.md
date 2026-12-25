# Shanghai 2019-02-01 public-data notes

## What is publicly available

The Shanghai Stock Exchange publishes trading rules, security lists, daily
statistics, and current public quote endpoints.  These sources are useful for
checking the market schedule and code universe.  I did not find a public
download of the full-market, millisecond-level Level-1 snapshot stream for
2019-02-01.  Historical minute bars are available from public data services,
but they do not reproduce the per-stock snapshot arrival order in the local
CSV.

Sources checked

- SSE stock and depository-receipt list
  <https://www.sse.com.cn/assortment/stock/list/share/>
- SSE stock-trading rules page
  <https://www.sse.com.cn/lawandrules/sselawsrules2025/stocks/exchange/>
- SSE public quote service used by the official site
  <https://yunhq.sse.com.cn:32042/v1/sh1/line/600000?select=time,price,volume,avg_price,amount>
- Baostock public `query_stock_basic` data for the date-filtered code-universe
  cross-check
  <https://baostock.com/>

## Trading schedule relevant to the file

The SSE trading rules state that stock auction trading uses

- 09:15--09:25 for the opening call auction
- 09:30--11:30 and 13:00--14:57 for continuous auction
- 14:57--15:00 for the closing call auction

The rules describe immediate quotes being transmitted through the communication
system.  They do not specify that a full-market snapshot must be sent every
three seconds.  The earlier three-second pattern is therefore an empirical
property of the first data source or its collection layer.

## Code-universe cross-check for 2019-02-01

Filtering public security metadata to

```text
exchange = Shanghai
code starts with 6
ipo_date <= 2019-02-01
out_date is empty or out_date > 2019-02-01
```

produced 1,453 securities.  The three-digit prefix counts were

| Prefix | Count |
|---|---:|
| 600 | 810 |
| 601 | 187 |
| 603 | 456 |

This is a reference universe, not a claim that every security appears in every
CSV snapshot.  Suspensions, missing records, and the data vendor's selected
instrument universe can make the file count smaller.

The date also predates the STAR Market, so the expected ordinary SSE stock
prefixes are 600, 601, and 603.  A 6xxxx code prefix is a useful validation
check.  Numeric code order is not a rule for the market-data delivery order.

## Interpretation for the new CSV

The analysis must keep these quantities separate

- `time` is the event or exchange time supplied in the record.  Values such as
  `09:30:08.050` and `09:30:08.150` should be preserved as distinct events
  until the data shows that they belong to one delivery batch.
- `clock` is the observed ordering clock in the file.  It is suitable for
  sorting records and measuring arrival gaps, while its physical meaning and
  unit must be confirmed from the data producer.
- An exact `time` value is a candidate batch label only when it is repeated for
  a substantial number of stocks.  If most exact time values contain one row,
  the new file is event-level data and the old snapshot grouping cannot be
  reused directly.

The standalone script `46_shanghai_market_structure_analysis.py` reports both
possibilities without forcing a 3-second window.
