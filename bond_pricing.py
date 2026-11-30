"""Bond pricing from first principles (Day 2).

The five mandatory functions - ``bond_price``, ``macaulay_duration``, ``modified_duration``,
``convexity`` and ``dv01`` - follow the signature given in the brief
``f(face, coupon_rate, ytm, years, freq=2)``.

Conventions
-----------
* ``years`` may be fractional. Cash flows fall at ``years*freq - k`` coupon periods from now
  (k = 0, 1, ...). ``bond_price`` returns the **dirty** (full) price, i.e. the PV of all
  remaining cash flows. Use ``clean_price`` to strip accrued interest.
* When one coupon period or less remains, Excel's ``PRICE`` switches to a simple-interest
  discount factor; we replicate that so the results can be validated cell-by-cell against Excel
  ``PRICE`` / ``DURATION`` / ``MDURATION`` (see the Excel validation workbook).
* Convexity is the discrete-time measure from the brief:
  ``sum(t(t+1) PV_t) / (P * freq^2 * (1+y/freq)^2)`` - expressed in years squared.
"""
from __future__ import annotations

import math
from typing import Tuple

import numpy as np

_EPS = 1e-9


def cash_flows(face: float, coupon_rate: float, years: float, freq: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    """Return (periods_from_now, cash_flow) arrays; ``periods`` is in coupon periods."""
    if years <= 0:
        raise ValueError("years must be positive")
    n = years * freq
    m = int(math.ceil(n - _EPS))
    tau = (n - m + 1) + np.arange(m, dtype=float)  # first value in (0, 1]
    cf = np.full(m, face * coupon_rate / freq, dtype=float)
    cf[-1] += face
    return tau, cf


def bond_price(face: float, coupon_rate: float, ytm: float, years: float, freq: int = 2) -> float:
    """Dirty price: PV of remaining cash flows discounted at the bond's YTM."""
    tau, cf = cash_flows(face, coupon_rate, years, freq)
    r = ytm / freq
    if len(tau) == 1:  # simple interest in the last coupon period (Excel PRICE convention)
        return float(cf[0] / (1.0 + tau[0] * r))
    return float(np.sum(cf / (1.0 + r) ** tau))


def accrued_interest(face: float, coupon_rate: float, years: float, freq: int = 2) -> float:
    """Accrued interest per ``face`` assuming linear accrual within the coupon period."""
    tau, _ = cash_flows(face, coupon_rate, years, freq)
    fraction_elapsed = 1.0 - tau[0]
    return float(face * coupon_rate / freq * fraction_elapsed)


def clean_price(face: float, coupon_rate: float, ytm: float, years: float, freq: int = 2) -> float:
    return bond_price(face, coupon_rate, ytm, years, freq) - accrued_interest(face, coupon_rate, years, freq)


def macaulay_duration(face: float, coupon_rate: float, ytm: float, years: float, freq: int = 2) -> float:
    """Macaulay duration in years (PV-weighted average time of cash flows)."""
    tau, cf = cash_flows(face, coupon_rate, years, freq)
    r = ytm / freq
    if len(tau) == 1:  # Excel DURATION: DSR/E / freq when <= 1 period left
        return float(tau[0] / freq)
    pv = cf / (1.0 + r) ** tau
    return float(np.sum(tau / freq * pv) / np.sum(pv))


def modified_duration(face: float, coupon_rate: float, ytm: float, years: float, freq: int = 2) -> float:
    """Modified duration = MacD / (1 + y/freq)  (== % price change per 1.00 change in yield)."""
    return macaulay_duration(face, coupon_rate, ytm, years, freq) / (1.0 + ytm / freq)


def convexity(face: float, coupon_rate: float, ytm: float, years: float, freq: int = 2) -> float:
    """Convexity (years^2) from the closed form in the brief (Section A1.3)."""
    tau, cf = cash_flows(face, coupon_rate, years, freq)
    r = ytm / freq
    pv = cf / (1.0 + r) ** tau
    return float(np.sum(tau * (tau + 1.0) * pv) / (np.sum(pv) * freq ** 2 * (1.0 + r) ** 2))


def dv01(face: float, coupon_rate: float, ytm: float, years: float, freq: int = 2) -> float:
    """Price value of a basis point per ``face`` of notional: ModD x Price / 10,000."""
    p = bond_price(face, coupon_rate, ytm, years, freq)
    return modified_duration(face, coupon_rate, ytm, years, freq) * p / 10_000.0


# ---------------------------------------------------------------------------------------------
# Numerical (finite-difference) risk measures - used to validate the closed forms and for
# bonds with embedded options (effective duration / effective convexity)
# ---------------------------------------------------------------------------------------------
def effective_duration(price_fn, y0: float, dy: float = 0.0001) -> float:
    """EffD = (P_down - P_up) / (2 P_0 dy); ``price_fn`` maps a yield to a price."""
    p0, p_up, p_dn = price_fn(y0), price_fn(y0 + dy), price_fn(y0 - dy)
    return (p_dn - p_up) / (2.0 * p0 * dy)


def effective_convexity(price_fn, y0: float, dy: float = 0.0001) -> float:
    """EffC = (P_down + P_up - 2 P_0) / (P_0 dy^2)."""
    p0, p_up, p_dn = price_fn(y0), price_fn(y0 + dy), price_fn(y0 - dy)
    return (p_dn + p_up - 2.0 * p0) / (p0 * dy ** 2)


def callable_price_fn(face: float, coupon_rate: float, years_to_maturity: float,
                      years_to_call: float, call_price: float = None, freq: int = 2):
    """Price function for a callable bond: price = min(price-to-maturity, price-to-call).

    This is the standard yield-to-worst / bullet-call approximation of the issuer's option and
    produces *negative convexity* when the call price caps the bond (yields below coupon).
    """
    cp = face if call_price is None else call_price

    def f(y: float) -> float:
        p_mat = bond_price(face, coupon_rate, y, years_to_maturity, freq)
        # price to call: coupons until call date, redeem at call price
        tau, cf = cash_flows(face, coupon_rate, years_to_call, freq)
        cf = cf.copy()
        cf[-1] += cp - face
        r = y / freq
        p_call = cf[0] / (1 + tau[0] * r) if len(tau) == 1 else float(np.sum(cf / (1 + r) ** tau))
        return min(p_mat, p_call)

    return f


# ---------------------------------------------------------------------------------------------
# Perpetual bonds (Case C4 / Bond Risk Lab perpetual module)
# ---------------------------------------------------------------------------------------------
def perpetual_macaulay(y: float) -> float:
    return (1.0 + y) / y


def perpetual_modified(y: float) -> float:
    return 1.0 / y


def perpetual_convexity(y: float) -> float:
    return 2.0 / y ** 2


# ---------------------------------------------------------------------------------------------
# Price-change estimators
# ---------------------------------------------------------------------------------------------
def price_change_pct(mod_dur: float, conv: float, dy: float, use_convexity: bool = True) -> float:
    """Approximate % price change for a yield change ``dy`` (decimal): -D dy + 0.5 C dy^2."""
    out = -mod_dur * dy
    if use_convexity:
        out += 0.5 * conv * dy ** 2
    return out


def full_reprice_change_pct(face: float, coupon_rate: float, ytm: float, years: float, dy: float,
                            freq: int = 2) -> float:
    p0 = bond_price(face, coupon_rate, ytm, years, freq)
    p1 = bond_price(face, coupon_rate, max(ytm + dy, 1e-6), years, freq)
    return p1 / p0 - 1.0
