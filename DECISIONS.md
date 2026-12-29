# Design notes

Why the study is built this way, and where it can be challenged.

## The question

No desk prices an autocallable with one flat vol, so there is no flat-vol comparison here. Showing that two models disagree would not be enough either: Farkas, Ferrari & Ulrych (2022) did that. The useful output is a rule that turns two forward quotes into a price correction in points.

## Data

S&P 500 options from the free HistoricalData.net sample. It has bid and ask, expiries up to 5 years, and terms that allow publishing results. Cboe's own site forbids derived works, and I could not establish the origin of the archives on Kaggle or GitHub. The price to pay is one semester of history.

The vendor replaced the file in December 2026 (one index close was corrected on five days). The numbers here come from the current file, and `get_data.py` warns if it changes again.

Forwards and discount factors come from put-call parity on each expiry. Parity is noisy at short dates, so below 0.4 year the discount factor uses the rate of the first longer expiry.

## Vol surface

SVI on each expiry, with penalties that keep the density and the calendar slope away from zero, because Dupire divides one by the other. eSSVI is arbitrage-free by construction, but it was up to three times further from the quotes on this data. I kept it as a second opinion: it moves the Phoenix by up to 0.42 point.

SVI does not fit inside the bid-ask everywhere. Short expiries are quoted 0.1 vol point wide and it misses them. Beyond 2 years the half-spread is about 0.4 point and the fit is usually inside.

## Which models count

38 parameter sets are run, and 15 of them miss the option surface by more than 0.35 vol point. With extreme vol-of-vol the particle method loses accuracy, and the price gap would then be a fitting error rather than a model difference. I only saw the need for a limit after looking at results, so `results/details.md` shows the rule for limits of 0.25, 0.35, 0.5 and none.

## Testing the rule

The slopes are fitted on the last day of the sample and frozen. A regression on all dates would fit better and prove nothing. Since every fitted model is a Heston variant, the same slopes are also applied to eight models with lognormal variance.

The two quotes are the 1-year smile starting in 1 year. One year is the first call date of the Phoenix. A 2-year or 3-year start would be closer to maturity, but the note is often gone by then.

## What the skew comparison can and cannot say

The skew quoted in the past gives a plausible range for the forward skew. It is not a forecast, and a risk-neutral forward smile carries a risk premium, so it need not match the smile that comes. This is why the README does not call local vol wrong.

## Bid-ask

Moving every vol to the bid or to the ask is the easy test. A skew error is worse for this product, so the study also refits with puts at the ask and calls at the bid, then the reverse. That moves the Phoenix by up to 0.37 point, against 0.23 for the parallel move.

## Maturity

Notes last 4 years rather than the more common 5, because the last listed expiry is under 5 years on several dates and the surface is never extrapolated.
