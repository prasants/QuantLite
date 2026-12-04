# Reference Results

Don't take our word for it. QuantLite reproduces the numbers published
in the papers it implements, and you can check that yourself in about a
second, offline:

```python
import quantlite as ql

ql.reference_check()
```

```text
All 29 published results reproduced, each to within one unit of the last digit the authors printed.
  check                                                      published   QuantLite   difference
  DSR example: luck threshold SR0                               0.1132    0.113172    -2.80e-05
  DSR example: N=100, skew -3, kurtosis 10                      0.9004    0.900397    -3.17e-06
  DSR example: N=46                                             0.9505    0.950502    +1.71e-06
  DSR example: N=88, normal returns                             0.9505    0.950491    -9.18e-06
  PSR: monthly SR 0.458, 2 years, normal                         0.982    0.981675    -3.25e-04
  PSR: 2 years, skew -2.448, kurtosis 10.164                     0.913    0.913361    +3.61e-04
  PSR: 3 years, same moments                                     0.953    0.953505    +5.05e-04
  MinTRL years, SR 2 vs 1, daily                                  2.73     2.73098    +9.84e-04
  MinTRL years, weekly                                            2.83     2.82883    -1.17e-03
  MinTRL years, monthly                                           3.24      3.2398    -1.99e-04
  MinTRL years, monthly hedge fund index                          4.99     4.99126    +1.26e-03
  E[max of 2 normals] = 1/sqrt(pi)                             0.56419     0.56419    -1.11e-16
  E[max of 3 normals] = 3/(2 sqrt(pi))                        0.846284    0.846284    -2.22e-16
  Normal 99% VaR, in standard deviations                       2.32635     2.32635    -1.26e-07
  Normal 99% expected shortfall                                2.66521     2.66521    +2.20e-07
  Normal 97.5% expected shortfall                               2.3378      2.3378    -2.08e-07
  Kelly fraction, even-money bet, p = 0.6                          0.2         0.2    +3.31e-09
  Kelly growth per bet at f*                                 0.0201355   0.0201355    +6.59e-17
  Parkinson vol, ln(H/L) = 0.02                              0.0120112   0.0120112    -2.08e-17
  Sharpe ratio of +2%, -1%, +2%, -1%                          0.288675    0.288675    -1.11e-16
  Sortino ratio of the same returns                           0.707107    0.707107    +0.00e+00
  Kelly fraction, coin paying +20% or -10%                         2.5         2.5    +0.00e+00
  Drawdown of -10% then +5%                                        0.1         0.1    -2.78e-17
  Black-Scholes call: S 42, K 40, r 10%, vol 20%, 6 months        4.76     4.75942    -5.78e-04
  Black-Scholes put, same inputs                                  0.81    0.808599    -1.40e-03
  Yield of a 10-year 5% bond priced at par                        0.05        0.05    +1.01e-08
  Effective number of bets, 4 equal uncorrelated bets                4           4    +0.00e+00
  Gumbel copula upper tail dependence, theta = 2              0.585786    0.585786    +0.00e+00
  Eigenvector centrality of the hub of a 5-node star          0.333333    0.333333    +0.00e+00
```

From a shell, `python -m quantlite.reference` prints the same table and
exits non-zero if anything fails, so it can sit in your own CI next to
your own tests.

## How agreement is judged

A published number is rounded to the digits the authors printed, and
the inputs behind it often are too: the probabilistic Sharpe examples
start from a monthly Sharpe of 0.458, itself rounded. So a check passes
when QuantLite agrees to within one unit of the last printed digit.
Exact closed forms, such as the expected maximum of two normal draws,
are held to a millionth. The differences are shown rather than hidden;
none is large enough to change a single printed digit by more than one.

## The sources

- **Bailey and Lopez de Prado (2014), "The Deflated Sharpe Ratio",
  Journal of Portfolio Management 40(5).** The worked example: a
  strategist tries 100 configurations of a Treasury auction trade and
  finds an annualised Sharpe of 2.5 over five years, with skewness -3
  and kurtosis 10. The luck threshold is 0.1132 per period, and the
  deflated Sharpe ratio 0.9004: not significant at 95%. At 46 trials it
  would have been 0.9505; with normal returns, 0.9505 at 88 trials.
- **Bailey and Lopez de Prado (2012), "The Sharpe Ratio Efficient
  Frontier", Journal of Risk 15(2).** The probabilistic Sharpe examples
  for a hedge fund with a monthly Sharpe of 0.458, and the minimum track
  record lengths for an annualised Sharpe of 2 against a benchmark of 1:
  2.73 years of daily data, 2.83 of weekly, 3.24 of monthly, and 4.99
  of monthly data with the moments of the HFR aggregate index.
- **Order statistics.** The expected maximum of two and of three
  standard normal draws, 1/sqrt(pi) and 3/(2 sqrt(pi)), exact (David and
  Nagaraja, 2003). These check the integral behind `versus_gaussian`'s
  worst-loss comparison.
- **The normal tail.** The 99% value at risk (2.326 standard deviations),
  the 99% expected shortfall (2.665), and the 97.5% expected shortfall
  (2.338), the level Basel's market-risk rules adopted because it sits
  close to the old 99% VaR under normality.
- **Kelly (1956).** For an even-money bet won with probability 0.6, the
  growth-optimal fraction is 2p - 1 = 0.2, and the growth rate at that
  fraction is log 2 + p log p + q log q per bet.
- **Parkinson (1980).** Range-based volatility: a bar whose high is
  e^0.02 times its low implies a per-period volatility of
  0.02 / (2 sqrt(ln 2)).
- **Sharpe (1994) and Sortino and Price (1994).** Four returns of +2%,
  -1%, +2%, -1% have a mean of 0.5%, a standard deviation of 1.732% and
  a downside deviation (below zero, over all four periods) of 0.707%:
  a Sharpe ratio of 1/sqrt(12) and a Sortino ratio of 1/sqrt(2) per
  period.
- **Thorp (2006).** A coin paying +20% or -10% has a growth-optimal
  fraction of (pa - qb) / (ab) = 2.5.
- **Drawdown.** A 10% loss in the first period is a 10% drawdown,
  measured from the starting value, whatever comes next.
- **Hull, "Options, Futures, and Other Derivatives".** The
  Black-Scholes-Merton example: a stock at 42, a strike of 40, a rate
  of 10%, volatility of 20% and six months to expiry give a call of
  4.76 and a put of 0.81.
- **Bonds.** A bond priced at par yields its coupon.
- **Meucci (2009), "Managing Diversification".** Four equal,
  uncorrelated bets are four effective bets.
- **Nelsen (2006), "An Introduction to Copulas".** A Gumbel copula with
  theta = 2 has upper tail dependence 2 - 2^(1/2).
- **Networks.** In a star of five nodes the hub holds a third of the
  eigenvector centrality and each leaf a sixth.

Beyond this page, the test suite checks every public function and
class against its definition (a closed form, a published number, an
identity, a hand computation or a simulation whose answer is known),
and a ledger test fails if one is added without a check. It also checks
the GARCH engine against the independent `arch` package: on 5,000
simulated observations the two agree on every parameter to within
0.0004.

## What the first run found

This page found a bug the first time it ran. QuantLite's standard error
of the Sharpe ratio had dropped the SR²/2 term that Mertens (2002)
derived for normal returns, and divided by n rather than n - 1. The
effect always ran the flattering way: probabilistic and deflated Sharpe
ratios came out slightly too generous, and minimum track records too
short. For monthly data the shortfall was about a sixth: 2.71 years
where the answer is 3.24. The old formula also returned the same number
of years whatever the data frequency, which hid the paper's central
point that less frequent data needs a longer record.

The corrected formulas reproduce every number above. The QuantLite
Score keeps its published QLS-1.0 arithmetic, so scores already issued
still verify; a corrected methodology would be a new version.
