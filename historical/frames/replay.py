"""Uniswap v3 tick replay and as-of liquidity features (CP_STATE_ACTION_SPEC.md §4).

Replays Initialize, Mint, Burn and Swap from pool creation in (block, tx index, log index) order; Collect is never read.
  Mint / Burn: liquidityNet[tickLower] +/- amount, liquidityNet[tickUpper] -/+ amount; active L changes iff tickLower <= tick < tickUpper.
  Swap: the event's post-swap tick and sqrtPriceX96 are taken as the new price; the replayed L is moved across every initialised
        tick between the old and new tick (up: L += net[t] for old < t <= new; down: L -= net[t] for new < t <= old) and compared with
        the event's own `liquidity` (E-replay). The state is then re-synchronised to the event value.
Features at the end-of-block state of b' (carried forward across blocks without events):
  DEPTH1   stablecoin amount (USD) that moves the ETH price up 1 bp inside the current tick range (closed form)
  IMP_BUY  ETH-price move (bp, > 0) from buying ETH with USD 50,000 of stablecoin, walking initialised ticks
  IMP_SELL ETH-price move (bp, > 0) from selling ETH worth USD 50,000 at the as-of price, walking initialised ticks
Fees are excluded (price impact only). A walk that exhausts initialised liquidity returns NaN.
"""
from __future__ import annotations

import bisect
import math
from collections import defaultdict

import numpy as np

REF_USD = 50_000.0
Q96 = 2 ** 96
SQ = math.sqrt(1.0001)


def sqrt_at(t):
    return 1.0001 ** (t / 2.0)


class Pool:
    def __init__(self, stable_is_token0, dec_stable=6, dec_eth=18):
        self.s0 = stable_is_token0; self.ds, self.de = dec_stable, dec_eth
        self.net = defaultdict(int); self.ticks = []; self.L = 0; self.tick = None; self.sqrt_x96 = None

    # ---- events
    def initialize(self, sqrt_x96, tick):
        self.sqrt_x96, self.tick = int(sqrt_x96), int(tick)

    def _net_add(self, t, d):
        old = self.net[t]; new = old + d; self.net[t] = new
        if old == 0 and new != 0:
            bisect.insort(self.ticks, t)
        elif old != 0 and new == 0:
            self.ticks.pop(bisect.bisect_left(self.ticks, t)); del self.net[t]

    def modify(self, lo, hi, d):
        """Mint (d > 0) / Burn (d < 0) of liquidity d on [lo, hi)"""
        if d == 0:
            return
        self._net_add(lo, d); self._net_add(hi, -d)
        if self.tick is not None and lo <= self.tick < hi:
            self.L += d

    def swap(self, sqrt_x96, tick, liquidity):
        """returns True iff the replayed active liquidity equals the event's"""
        t0, t1 = self.tick, int(tick); L = self.L
        if t1 > t0:
            i, j = bisect.bisect_right(self.ticks, t0), bisect.bisect_right(self.ticks, t1)
            for t in self.ticks[i:j]:
                L += self.net[t]
        elif t1 < t0:
            i, j = bisect.bisect_right(self.ticks, t1), bisect.bisect_right(self.ticks, t0)
            for t in self.ticks[i:j]:
                L -= self.net[t]
        ok = L == int(liquidity)
        self.L, self.tick, self.sqrt_x96 = int(liquidity), t1, int(sqrt_x96)
        return ok

    # ---- prices and features
    def eth_usd(self, s=None):
        s = self.sqrt_x96 / Q96 if s is None else s; p = s * s
        return 10 ** (self.de - self.ds) / p if self.s0 else p * 10 ** (self.de - self.ds)

    def depth1(self):
        s = self.sqrt_x96 / Q96; L = float(self.L)
        raw = L / s * (SQ - 1.0) if self.s0 else L * s * (SQ - 1.0)
        return raw / 10 ** self.ds

    def _walk(self, amount_in, token0_in, max_cross=100_000):
        s = self.sqrt_x96 / Q96; L = float(self.L); tick = self.tick; rem = float(amount_in); ticks, net = self.ticks, self.net
        for _ in range(max_cross):
            if token0_in:                                                        # price (token1/token0) falls: next initialised tick at or below
                k = bisect.bisect_right(ticks, tick) - 1
                if k < 0:
                    return np.nan
                t = ticks[k]; sb = sqrt_at(t)
                if L > 0:
                    need = L * (1.0 / sb - 1.0 / s)
                    if rem <= need:
                        return 1.0 / (1.0 / s + rem / L)
                    rem -= need
                s = sb; L -= net[t]; tick = t - 1
            else:                                                                # price rises: next initialised tick above
                k = bisect.bisect_right(ticks, tick)
                if k >= len(ticks):
                    return np.nan
                t = ticks[k]; sb = sqrt_at(t)
                if L > 0:
                    need = L * (sb - s)
                    if rem <= need:
                        return s + rem / L
                    rem -= need
                s = sb; L += net[t]; tick = t
            if L < 0:
                return np.nan
        return np.nan

    def impacts(self, ref_usd=REF_USD):
        """(IMP_BUY, IMP_SELL) in bp of the ETH price, both > 0"""
        s = self.sqrt_x96 / Q96; px = self.eth_usd(s)
        stable_in = ref_usd * 10 ** self.ds; eth_in = ref_usd / px * 10 ** self.de
        sb = self._walk(stable_in, token0_in=self.s0)                            # buy ETH: stablecoin in
        ss = self._walk(eth_in, token0_in=not self.s0)                           # sell ETH: WETH in
        f = lambda x: abs(2e4 * math.log(x / s)) if np.isfinite(x) and x > 0 else np.nan
        return f(sb), f(ss)

    def features(self):
        ib, isl = self.impacts()
        return (self.eth_usd(), self.depth1(), ib, isl, float(self.L), self.tick)


def replay(ev, need, stable_is_token0, block_month=None):
    """ev: dict of equal-length sequences ev, b, tick_lower, tick_upper, amount, sqrt_price_x96, tick, liquidity, sorted by (b, ti, li).
    need: sorted unique block numbers b' whose END state is wanted. Returns (feature array [len(need) x 6], replay stats).
    block_month: optional callable b -> 'YYYY-MM' (or None outside the study range) for per-month E-replay counts."""
    P = Pool(stable_is_token0); need = np.asarray(need, np.int64); out = np.full((len(need), 6), np.nan); j = 0
    per = defaultdict(lambda: [0, 0]); stats = dict(swaps=0, swap_L_match=0, mint=0, burn=0, zero_burn=0, initialize=0, net_sum_nonzero_checks=0)
    n = len(ev["b"]); last_b = None
    for i in range(n):
        b = int(ev["b"][i])
        if b != last_b:
            while j < len(need) and need[j] < b:                                 # every wanted b' before this block sees the current end state
                if P.tick is not None:
                    out[j] = P.features()
                j += 1
            last_b = b
        e = ev["ev"][i]
        if e == "Swap":
            ok = P.swap(ev["sqrt_price_x96"][i], ev["tick"][i], ev["liquidity"][i]); stats["swaps"] += 1; stats["swap_L_match"] += ok
            if block_month is not None:
                m = block_month(b)
                if m is not None:
                    per[m][0] += 1; per[m][1] += ok
        elif e == "Mint":
            P.modify(int(ev["tick_lower"][i]), int(ev["tick_upper"][i]), int(ev["amount"][i])); stats["mint"] += 1
        elif e == "Burn":
            a = int(ev["amount"][i]); stats["burn"] += 1; stats["zero_burn"] += a == 0
            P.modify(int(ev["tick_lower"][i]), int(ev["tick_upper"][i]), -a)
        elif e == "Initialize":
            P.initialize(ev["sqrt_price_x96"][i], ev["tick"][i]); stats["initialize"] += 1
        if i % 1_000_000 == 0 and sum(P.net.values()) != 0:
            stats["net_sum_nonzero_checks"] += 1
    while j < len(need):
        if P.tick is not None:
            out[j] = P.features()
        j += 1
    stats["net_sum_final"] = int(sum(P.net.values())); stats["initialised_ticks_final"] = len(P.ticks)
    stats["per_month"] = {m: {"swaps": v[0], "L_match": v[1], "share": v[1] / v[0]} for m, v in sorted(per.items())}
    return out, stats
