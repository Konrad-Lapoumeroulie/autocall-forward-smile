# Same options, different autocall price: which quote decides?

[![tests](https://github.com/Konrad-Lapoumeroulie/autocall-forward-smile/actions/workflows/tests.yml/badge.svg)](https://github.com/Konrad-Lapoumeroulie/autocall-forward-smile/actions/workflows/tests.yml)

A desk fits its model to listed options, then prices an autocallable note with it. Local vol and local-stochastic vol can both fit the options and still disagree on the note. I measure that disagreement on S&P 500 options (bid and ask, one date a week from July to December 2022, 4-year notes) and look for the market quotes that would settle it.

On the Phoenix note, local-stochastic vol is 1.5 to 1.9 points of notional above local vol. The options' bid-ask is too small to explain it: even with puts at one side of the spread and calls at the other, the price moves by 0.37 point at most.

The usual explanation is forward skew. It is not enough. On 30 December, seven models with a forward skew between 3.4 and 3.9 points put the Phoenix anywhere from 0.4 to 2.0 points above local vol. Adding the forward at-the-money vol brings the typical error of a linear rule from 0.67 to 0.09 point on six other dates of the same semester:

> Phoenix gap to local vol = 0.29 x (extra forward skew) - 0.34 x (extra forward ATM vol), all in points

![Predicted against actual price gaps](results/two_quotes.png)

*One dot is one model on one date, against local vol fitted to the same options. Slopes fitted on 30 December 2022 and frozen.*

<!-- rule -->
| Note | Quotes used | Typical error (points) | Variance explained | Spread between models |
|---|---|---|---|---|
| Phoenix | Forward skew | 0.67 | none | 0.57 |
| Phoenix | Forward ATM vol | 0.46 | 34% | 0.57 |
| Phoenix | Both | 0.09 | 98% | 0.57 |
| Athena | Forward skew | 0.23 | 73% | 0.44 |
| Athena | Forward ATM vol | 0.53 | none | 0.44 |
| Athena | Both | 0.12 | 92% | 0.44 |
<!-- /rule -->

"None" means worse than assuming that every model gives the average gap. Forward quotes are for the 1-year smile starting in 1 year, and skew is the 90% vol minus the 110% vol. The rule was fitted on Heston-type models. On lognormal-variance models it stays within 0.21 point, slightly low each time.

**How much evidence is this?** The gap has the same sign and size on all 28 dates, but it moves slowly (week-to-week autocorrelation 0.70), so those dates carry about as much information as five independent ones. The six test dates come from the same half-year. This is one market regime, not a general law.

## Where the gap comes from

Both models agree on where the index ends, since they fit the same options. They disagree on the path. Under local-stochastic vol, more of the paths that finish below the 60% barrier were called on the way, so the holder takes a capital loss 9.6% of the time instead of 11.1%. The rule splits the average gap of 1.7 points evenly: 0.9 from a lower forward ATM vol, 0.9 from a steeper forward skew.

Local vol expects a 1-year skew of 2.4 to 3.0 points one year ahead. The skew quoted over the period was 4.5 to 6.5. The models that land in that range put the Phoenix 1.1 to 1.7 points above local vol.

## Did either model predict the smile that came?

Each model implies a smile for 13 weeks later. Here is the average error on the skew against the smile then quoted, in vol points, with the mean absolute error in brackets (14 overlapping windows):

<!-- forecast -->
| Smile maturity | Skew seen | Local vol | Local-stochastic | Smile unchanged |
|---|---|---|---|---|
| 3 months | 7.2 | -1.3 (1.3) | -0.6 (0.8) | +1.5 (1.5) |
| 6 months | 6.4 | -0.9 (1.0) | +0.6 (0.6) | +0.9 (1.0) |
| 1 year | 5.2 | -0.6 (0.7) | +0.8 (0.8) | +0.6 (0.7) |
<!-- /forecast -->

Neither wins. Local vol is too flat at every maturity. Local-stochastic vol is closer at 3 and 6 months, not at 1 year. Six months of data cannot test the 1 to 3 year horizon that matters most for the note.

## Method

1. Forwards and discount factors from put-call parity, so no rate or dividend is assumed.
2. SVI surface without arbitrage, about 0.3 vol point from mid quotes on average.
3. Local vol by finite differences, local-stochastic vol by the particle method. 36 parameter sets around a Heston fit. The two pricers agree within 0.15 point when vol-of-vol is near zero.
4. A model counts only if it reprices the option surface within 0.35 vol point. 15 of 38 fail and are dropped. The limit was set after seeing results; the rule also holds at 0.25 and 0.5.

The Phoenix pays a quarterly coupon above 70%, is called above 100% from year 1, and puts capital at risk below 60% at maturity. The Athena is yearly, and its coupons accumulate until it is called.

## Limits

- Rising rates and vol above 20% throughout. Nothing here covers a calm market or a crash.
- The forward-start quotes come from the models. They trade over the counter and I have none, so the rule says what to ask for, not what the answer is.
- Switching the surface from SVI to eSSVI moves the Phoenix by up to 0.42 point, more than the bid-ask.
- One index, no issuer funding spread, no jumps. Many US notes are worst-of, which is not covered.
- That local-stochastic vol prices autocallables above local vol is known ([Farkas, Ferrari & Ulrych, 2022](https://www.sfi.ch/en/publications/n-22-71-pricing-autocallables-under-local-stochastic-volatility)). What I add is the size against bid-ask, the two-quote rule and the forecast test.

## Run

```
pip install -r requirements.txt
python run_all.py     # tests, 250 MB download, study, figures: about 25 minutes on 4 cores
```

Option data: [HistoricalData.net](https://historicaldata.net), free sample. Its licence forbids sharing the files, so they are downloaded, not included.

[Design notes](DECISIONS.md) · [Data and licence](data/SOURCES.md) · [All results](results/details.md)
