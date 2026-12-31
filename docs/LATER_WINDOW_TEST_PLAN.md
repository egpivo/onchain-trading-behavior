# Test plan for the later window

*Shen-Ning Tung and Wen-Ting Wang · version 1.0 · takes effect when the pull request adding this file is merged after both authors approve*

This plan follows the paper [arXiv:2612.41768](https://arxiv.org/abs/2612.41768). “V1” is the paper's frozen model and protocol. “November” is the development exercise of November 2026 (Table 11 of the paper), whose [code](https://github.com/egpivo/onchain-trading-behavior/blob/f14121a/historical/outputs/smooth_benchmark.py) is public.

## 1. Question

Do the latent classes predict swap direction better than two smooth summaries of each address's past gap-closing? The paper leaves the wider question, whether they add to observable trading history in general, open; this test covers part of it. Two exploratory questions follow: does class C's opposite response to the price gap survive a fresher gap, and does it appear among transactions with a single observed Uniswap v3 swap?

We record this protocol publicly before the window opens. We freeze the models and scoring code before collecting any data from the window, including data collected retrospectively from its start. We report the results whatever they show.

## 2. Window and data

| Item | Choice |
| --- | --- |
| Pool | WETH/USDT 0.01% only. It is the only pool that met the support rule in every month, and the only one where the simple rule left much of the gain unexplained. |
| Window | January 1 to March 31, 2027 (UTC) |
| If the final plan is not on record before January 1, 2027, 00:00 UTC | The window starts on the first day of the month after it is recorded, and still lasts three months. |
| Left out | October and November 2026 are already scored. December 2026 swaps already exist, so we cannot rule out that someone has seen them. |
| Swaps scored | As in the paper: the first swap of each transaction in the pool, solver-settled orders excluded, complete state, signed by one of the 3,849 addresses in the V1 fit. Every model is scored on the same swaps. The single-swap filter of Section 5 does not apply here. |

**Support check.** Before any direction is examined, apply the [V1 support rule](https://github.com/egpivo/onchain-trading-behavior/blob/f14121a/docs/STATE_CELLS.md) to the whole window, as in Appendix B of the paper. It uses the window's complete-state swaps from the fitted addresses, and only their market states and addresses. The conditional mutual information test in the same document, and its version without the five most active addresses, are not part of this check.

- **Passes on three months:** score the three months once.
- **Fails on three months:** extend the window once, by three months, and repeat the check on all six months together. If it passes, score the six months together, once. The first three months are not scored on their own.
- **Fails on six months:** nothing is scored, and the result is inconclusive.

## 3. Models, all fixed in advance

| Model | What is fixed |
| --- | --- |
| Class model (K = 3) and shared-response model | The stored V1 fits. Nothing is refitted. |
| Smooth-Gap and Smooth-All | The settings chosen in development: 3 degrees of freedom, penalty 3.0. Refitted once, as set out below. No new tuning. |
| K = 2 | Secondary. The [stored fit](https://huggingface.co/datasets/onchain-trading-research/onchain-trading-behavior-data/blob/34e4b54a7fe07685f05811303edb7e707c04dd61/results/fitted_models/p2_followup/k2_fit.pkl) on the V1 fitting rows, penalty 3.0 (SHA-256 `002a36ddd2b4ae90aed4b315ee0afa9d935df0a804f00c7394f413117f3ccc9c`). Nothing is refitted. |
| Gap-closing rule | Secondary. An address is marked if it has at least 20 fitting swaps with an absolute scaled gap of at least one, and at least 80% of them close the gap. All other addresses are unmarked. The model has the class model's structure and penalties, with these two groups fixed, as in the [published code](https://github.com/egpivo/onchain-trading-behavior/blob/f14121a/historical/scoring/baselines.py) (`B2_arb`). |

Smooth-Gap lets only the response to the price gap vary with an address's past gap-closing share. Smooth-All lets all seven responses vary with it.

**Refitting the smooth models.** In November they were fitted on training swaps only and scored on validation. Here they are refitted on training and validation swaps together, because the stored class model was. This is a new choice for this test. It gives both sides the same history.

| Quantity | Computed from |
| --- | --- |
| Fitting rows | The capped training and validation swaps of the 3,849 fitted addresses, exactly those of the V1 refit (`wexp_fit` in the scoring code) |
| Past gap-closing share | The same rows, counting swaps with an absolute scaled gap of at least one |
| Shrinkage toward the pooled share | Beta-binomial prior re-estimated on those counts, by the November method |
| Spline knots and scaling | The shrunken shares of the 3,849 addresses, each counted once, by the November rule |
| Address centers | Each address's mean state over the same rows, as stored with the V1 refit |
| State scaling, shared-response basis and other penalties | Unchanged from V1 |

**Freeze.** Store these quantities with the four core models: K = 3, shared response, Smooth-Gap and Smooth-All. Finalize those models and the scoring code and add their checksums to the public record before collecting any data from the window. The refits use only data through December 2025.

**Secondary models.** They meet the same freeze: their specification, inputs, scoring code and fits are final, with checksums in the public record, before any data from the window are collected. K = 2 already has a stored fit. The gap-closing rule is refitted once from the published code. Before the freeze, score the refit on the original V1 test swaps. Its gain over the shared-response model must be within 0.0005 nats per swap of the archived value, 0.0644436851 (reported as 0.064 in the paper). If a secondary model misses the freeze, we report its comparison as unavailable and give the reason. The main test goes ahead without it.

## 4. Main test

Both contrasts are paired differences in log score on the same swaps, with every swap weighted equally. The 95% intervals resample operators (2,000 draws, seed 20261128 as in November). Operators are those of the stored V1 mapping.

1. **Class model minus Smooth-Gap.** This is the primary contrast from November.
2. **Class model minus Smooth-All.** We use it for a claim only if the first contrast shows an advantage. This fixed order avoids a correction for two tests.

The second step matters. In development, the class model beat Smooth-Gap by 0.018 [0.006, 0.029] but not Smooth-All (−0.004 [−0.011, 0.001]). Beating Smooth-Gap alone would leave the broader summary as an equally good explanation.

**How we read each contrast.** The 0.010 threshold is the one fixed in November.

- **Advantage:** the estimate is at least 0.010 nats per swap and the interval is above zero.
- **No material advantage:** the whole interval is below 0.010.
- **Unclear:** anything else.

An advantage means that the estimate reaches 0.010 and the true difference is likely above zero. It does not show that the true difference exceeds 0.010.

| Minus Smooth-Gap | Minus Smooth-All | Conclusion for this pool |
| --- | --- | --- |
| Advantage | Advantage | The classes predict better than these two smooth summaries of past gap-closing. Other summaries of trading history remain untested. |
| Advantage | No material advantage | No material advantage over Smooth-All under the 0.010 criterion. The advantage over Smooth-Gap does not carry over to the broader summary. |
| Advantage | Unclear | The classes add to the gap response. Whether they add to the broader summary stays open. |
| No material advantage | Reported only | No material advantage over Smooth-Gap under the 0.010 criterion. |
| Unclear | Reported only | Inconclusive. |

**Always reported alongside**

- Both contrasts with every operator weighted equally, as a sensitivity analysis. Each weighting follows the same two steps on its own: Smooth-All counts under a weighting only if Smooth-Gap shows an advantage under that same weighting. The two weightings disagree when they fall in different rows of the table. That disagreement is then the result, extending the November rule. We state the swap-weighted conclusion as holding per swap, and the equal-operator conclusion beside it. This may happen: against Smooth-Gap, the development readings differed (0.018 [0.006, 0.029] per swap, −0.001 [−0.007, 0.005] per operator).
- Both contrasts without the largest operator.
- The original test, class model minus shared response, as a repeat in the same pool.
- Class model minus each eligible secondary model on the same scoring rows, reported as secondary comparisons.
- Monthly values, the share of swaps scored, and the effective number of operators.

## 5. Two exploratory tests of class C

Class C buys ETH more often when ETH is more expensive in the pool. Both tests use the *gap spread*: its share of buys when the gap is at least 5 basis points, minus its share when the gap is at most −5. It was +0.71 in the fitting period. Class memberships stay frozen. A cell needs both at least 1,000 weighted swaps and at least 20 operators.

Weighted swaps are not a count of observed swaps: they are the sum, over the swaps in the cell, of each swap's address's class C membership probability under the stored V1 fit, as in the [released class-response code](https://github.com/egpivo/onchain-trading-behavior/blob/f14121a/historical/outputs/p2_economics.py#L106-L108). The buy share uses the same weights.

**Operators.** This is a separate count, as in Table 13 of the paper: the number of distinct operators with at least one swap in the cell from an address whose class C membership probability is strictly above 0.5. It counts operators, not addresses or swaps. The mapping is the stored V1 mapping (Appendix E of the paper; [code](https://github.com/egpivo/onchain-trading-behavior/blob/f14121a/historical/outputs/p2_economics.py#L33-L38)). Addresses with the same most frequent destination contract (`tx_to`) in the fitting period form one operator if that contract is not on the code's public-contract list and at least two addresses share it. Every other address is its own operator.

**Insufficient support.** If a cell misses either threshold, mark it as *insufficient support* and do not report a spread that requires it. This is not an *unclear* result. In this section, *unclear* applies only when the cells meet both thresholds but the interval does not permit a clear reading.

First, check that the spread is still positive in the new window with the paper's lagged gap. If its interval includes zero, the test did not establish that the pattern recurs. If the whole interval is below zero, the pattern reversed. In either case, we report the two tests but do not interpret them.

**If the lagged spread lacks support.** If either of its cells misses a threshold, mark the lagged spread as *insufficient support*, not *unclear*. This applies to the opening check above and to the lagged baseline on the common sample of the timing test. Without that baseline, we do not report differences from it or interpret the timing test. Support for the routing test is judged on its own cells. They use the same lagged gap on a subset of the swaps in the opening check, so whenever a cell of that check misses a threshold, the matching routing cell misses it too.

| Test | Comparison | Reading |
| --- | --- | --- |
| **Timing** | The spread with the lagged gap against the spread with a fresher gap (G_NEW) | Fresher spread above zero: the pattern persists under the G_NEW definition. Below zero: the pattern reverses under the G_NEW definition. Otherwise unclear. |
| **Routing** | The spread among transactions with a single observed Uniswap v3 swap (about 66% of the fitting-period swaps) | Above zero: the pattern also appears among these transactions. Otherwise unclear. |

"Above" and "below" zero refer to the whole 95% interval.

**Timing details**

| Gap | Pool price | Exchange price |
| --- | --- | --- |
| Lagged, as in the paper | End of the latest block at least 24 seconds before the swap's block | Last close before a point 12 seconds before the block's timestamp |
| G_NEW, the main fresher gap | End-of-block state of the last block with `pool_block_time <= target_block_time - 12 seconds` | Last Binance one-second close strictly before the target block timestamp, at most two seconds old |
| S1, a sensitivity check | Pool state just after the last earlier swap in the target pool within the same block. Use the G_NEW state when the block contains no earlier swap in that pool. | Same as G_NEW |

- G_NEW and S1 differ only in the pool price. G_NEW uses no information from inside the swap's block.
- G_NEW uses the single pool-state cutoff in the table, based on the block timestamps. This is the rule used in the Appendix E implementation.
- The timing reading comes from G_NEW. S1 is reported beside it. If S1 gives a different reading, we say that the result depends on price moves within the block.
- **Age limit.** At each timestamp, the exchange close must be strictly earlier and at most 2 seconds old. This is the paper's rule for ETHUSDT, applied to all three gaps.
- All three spreads use the same swaps, with every pool price available and every exchange close within the age limit. Report the total excluded and the reasons for exclusion.
- We report the difference between each fresher spread and the lagged spread, with an interval from the same operator draws.

**Routing details**

- The filter follows Table 13. It applies only to the routing diagnostic and keeps a scored swap when it is the only observed Uniswap v3 swap in its transaction, counted across all Uniswap v3 pools in the event data.
- For every block containing a WETH/USDT 0.01% swap, retrieve all Uniswap v3 Swap events in that block and count them by transaction across pools. The count uses event logs. Swaps on other venues are outside its coverage.

These tests describe a pattern. The timing test compares two definitions of the gap and is not a causal identification. Neither test identifies a strategy, and neither affects the main test.

## 6. What the test can and cannot show

- **Power, for Smooth-Gap only.** As an illustration, take the development standard error of 0.00575 (the width of the 95% interval, taken from its unrounded endpoints, divided by 3.92) and a normal approximation. The first contrast then shows an advantage about 88% of the time if the true difference is 0.018, but only about 35% if it is 0.009. The new window may be less precise, because few operators are likely to dominate it, so the real chances may be lower. These figures do not cover Smooth-All, where the development estimate was slightly negative. The class model's gain over the shared response has roughly halved since development, from 0.126 to 0.057 and 0.070 in October and November. An unclear result is therefore a real possibility.
- **Few operators.** October and November had about 6 effective operators, and the largest held 38 to 39% of scored swaps. Intervals from so few operators are approximate.
- **Shrinking coverage.** The scored share of complete-state swaps was 15% in October and 10% in November, mostly because new addresses have no history in the frozen fit.
- **Support is close to the limit.** The rule needs 50 addresses active across cells; October and November had 60 each.
- **Scope.** The result covers one pool and addresses fitted on data to December 2025.

## 7. Steps and safeguards

| When | Step | Who |
| --- | --- | --- |
| Before January 1, 2027, 00:00 UTC | Agree on the plan and publish this protocol and its methodological specifications in the public repository. | Shen-Ning opens the pull request and Wen-Ting merges it |
| Before collecting any data from the agreed window | Refit the two smooth models. Test the full pipeline on 2026 data with shuffled directions, so no real result is seen. Freeze the four core models, any eligible secondary comparisons, and the scoring code. Add the checksums to the public record. | Wen-Ting |
| From the start of the window until scoring | Do not query, plot or summarize directions in the window that is actually used, including any extension. This covers the research dashboard: it shows no directions, buy shares, class results or scores from the window. Log any access to the data. | Both |
| After the window ends (April 2027 as planned) | Build the data, run the support check, then follow Section 2. | Wen-Ting |
| After scoring | Review the results together and report them, whatever they show. An inconclusive result is reported as inconclusive. Release the scoring code and the aggregate results. | Both |

If a run fails, keep the error output and the old script, note the fix, and rerun. Any change to this plan after it is recorded is dated and explained, and the affected result is labeled exploratory.
