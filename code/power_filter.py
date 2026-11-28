"""Past-only, seasonal-preserving repair of large daily power reductions.

Input is daily measured / weather-expected output, NOT raw AC kW. Ordinary
measurements pass through unchanged. A forward structural Kalman model supplies
the reference only for large downward excursions. No RTS or prefix refitting.
"""
from collections import deque
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PowerFilterConfig:
    period_days: float = 365.25
    harmonics: int = 2
    warmup_observations: int = 90
    residual_window: int = 365
    scale_min_observations: int = 30
    noise_floor_log: float = .015
    gate_sigma: float = 4.
    min_drop_fraction: float = .10
    max_repair_observations: int = 30
    max_missing_gap: int = 2
    recovery_confirm_observations: int = 1
    exit_drop_fraction: float = .03
    persistent_warning_observations: int = 30
    season_calibration_days: int = 0
    season_min_observations: int = 260
    q_level: float = (2e-4)**2
    q_slope: float = (2e-7)**2
    q_season: float = (2e-5)**2

    @classmethod
    def stronger(cls):
        """Global v2 potential-output profile; retains persistent-loss warnings.

        180 low observations is a counterfactual repair budget, not evidence
        that six months of lost generation were a measurement error.
        """
        return cls(min_drop_fraction=.06, gate_sigma=3., max_repair_observations=180,
                   recovery_confirm_observations=3, exit_drop_fraction=.05)

    @classmethod
    def bootstrap_safe(cls):
        """v3: calibrate season from a robust past-only first annual cycle."""
        from dataclasses import replace
        return replace(cls.stronger(), season_calibration_days=365)

    def __post_init__(self):
        if not (self.period_days > 0 and 0 < self.min_drop_fraction < 1):
            raise ValueError('Invalid period or drop fraction')
        for name in ('harmonics', 'warmup_observations', 'residual_window',
                     'scale_min_observations', 'max_repair_observations', 'max_missing_gap',
                     'recovery_confirm_observations', 'persistent_warning_observations',
                     'season_calibration_days', 'season_min_observations'):
            v = getattr(self, name)
            if isinstance(v, bool) or int(v) != v or v < 0:
                raise ValueError(f'{name} must be a nonnegative integer')
        if self.season_calibration_days and self.season_min_observations < 30:
            raise ValueError('Season calibration requires at least 30 past observations')
        if self.recovery_confirm_observations < 1 or not 0 < self.exit_drop_fraction < self.min_drop_fraction:
            raise ValueError('Recovery needs positive confirmation and an exit threshold below entry')
        if self.warmup_observations < self.scale_min_observations or self.scale_min_observations < 1:
            raise ValueError('Warmup must include scale calibration')
        if self.residual_window < self.scale_min_observations:
            raise ValueError('Residual window too short')
        if self.noise_floor_log <= 0 or self.gate_sigma <= 0:
            raise ValueError('Noise floor and gate must be positive')
        if min(self.q_level, self.q_slope, self.q_season) < 0:
            raise ValueError('Process variances must be nonnegative')


class CausalPowerFilter:
    """One step per CALENDAR day; use NaN steps for missing days.

    Serialisable state supports append-only deployment. The first valid value
    initializes the level; it cannot be classified without a historical prior.
    Zero output with a valid positive denominator is an outage observation,
    whereas NaN means missing telemetry and is never synthesized.
    """
    def __init__(self, config=None):
        self.config = config or PowerFilterConfig()
        c = self.config
        self.size = 2 + 2*c.harmonics
        self.F = np.eye(self.size)
        self.F[0, 1] = 1.
        self.Q = np.diag([c.q_level, c.q_slope] + [c.q_season]*(self.size-2))
        self.m = np.zeros(self.size)
        self.P = np.diag([.2**2, (5e-5)**2] + [.08**2]*(self.size-2))
        self.day = 0
        self.initialized = False
        self.accepted = 0
        self.low_run = 0
        self.high_run = 0
        self.recovery_run = 0
        self.missing_run = 0
        self.errors = deque(maxlen=c.residual_window)
        self.low_errors = deque(maxlen=7)
        self.high_errors = deque(maxlen=7)
        self.warm_logs = deque(maxlen=max(30, c.scale_min_observations))
        self.season_calibrated = c.season_calibration_days == 0
        self.calibration_logs = deque(maxlen=max(730, 2*c.season_calibration_days))

    def _initialize_season_from_prefix(self):
        """Robust harmonic regression using ONLY observations before this day.

        Fit once; do not revise any past outputs or re-fit the whole test series.
        Express the slope in years while fitting, then transform to per day.
        """
        c = self.config
        history = np.asarray(self.calibration_logs, float)
        times, y = history[:, 0], history[:, 1]
        location = np.median(y)
        spread = max(c.noise_floor_log, float(1.4826*np.median(abs(y-location))))
        # Initial near-zero commissioning telemetry can otherwise be explained
        # by a huge slope plus harmonics, even under Huber regression.
        keep = abs(y-location) <= max(.25, 4*spread)
        times, y = times[keep], y[keep]
        anchor = self.day-1
        phase = 2*np.pi*times/c.period_days
        X = np.column_stack([np.ones(len(y)), (times-anchor)/365.25] +
            [f(k*phase) for k in range(1, c.harmonics+1) for f in (np.sin, np.cos)])
        beta = np.zeros(self.size)
        beta[0] = np.median(y)
        prior = beta.copy()
        widths = np.array([.5, .05] + [.10]*(self.size-2))
        for _ in range(12):
            residual = y-X@beta
            center = np.median(residual)
            scale = max(c.noise_floor_log, float(1.4826*np.median(abs(residual-center))))
            weights = np.minimum(1., 1.5*scale/np.maximum(abs(residual), 1e-12))
            penalty = np.diag(scale**2/widths**2)
            precision = X.T@(weights[:, None]*X)+penalty
            beta = np.linalg.solve(precision, X.T@(weights*y)+penalty@prior)
        T = np.eye(self.size)
        T[1, 1] = 1/365.25
        self.m = T@beta
        self.P = T@(np.linalg.inv(precision)*scale**2)@T.T
        residual = y-X@beta
        # The outlier pulse/outage is not a reference-noise training observation.
        clean = residual[abs(residual-np.median(residual)) <= 3*scale]
        self.errors.clear()
        self.errors.extend(clean[-c.residual_window:])
        self.low_run = self.high_run = self.recovery_run = 0
        self.low_errors.clear()
        self.high_errors.clear()
        self.initialized = True
        self.season_calibrated = True

    def _scale(self):
        c = self.config
        if len(self.errors) < c.scale_min_observations:
            return 0., c.noise_floor_log
        e = np.asarray(self.errors)
        center = float(np.median(e))
        return center, max(c.noise_floor_log, float(1.4826*np.median(abs(e-center))))

    def step(self, ratio):
        """Classify against a prior, then update; never score a posterior fit."""
        c = self.config
        if (not self.season_calibrated and self.day >= c.season_calibration_days
                and len(self.calibration_logs) >= c.season_min_observations):
            self._initialize_season_from_prefix()
        phase = 2*np.pi*self.day/c.period_days
        H = np.array([1., 0.] + [v for k in range(1, c.harmonics+1)
                                     for v in (np.sin(k*phase), np.cos(k*phase))])
        if self.initialized:
            self.m = self.F@self.m
            self.P = self.F@self.P@self.F.T + self.Q
        self.day += 1
        finite = np.isfinite(ratio) and ratio >= 0
        if not finite:
            self.missing_run += 1
            if self.missing_run > c.max_missing_gap and c.recovery_confirm_observations == 1:
                self.low_run = 0
                self.low_errors.clear()
                self.high_run = 0
                self.high_errors.clear()
            # v2: missing telemetry cannot prove recovery or reset the budget.
            self.recovery_run = 0
            return self._result(np.nan, np.nan, np.nan, np.nan, False, 'missing', 0.)
        self.missing_run = 0
        if not self.initialized:
            if ratio == 0:
                return self._result(0. if self.season_calibrated else np.nan,
                                    np.nan, np.nan, np.nan, False, 'uninitialized_zero', 0.)
            self.m[0] = np.log(ratio)
            self.initialized = True
        observed = float(np.log(max(ratio, 1e-12)))
        prior = float(H@self.m)
        center, scale = self._scale()
        forecast_variance = max(float(H@self.P@H), 0.)
        sigma = np.sqrt(scale**2 + forecast_variance)
        threshold = max(-np.log1p(-c.min_drop_fraction), c.gate_sigma*sigma)
        innovation = observed-prior
        deviation = innovation-center
        reference = float(np.exp(prior+center))
        mature = self.accepted >= c.warmup_observations
        if not self.season_calibrated:
            if ratio > 0:
                self.calibration_logs.append((self.day-1, observed))
                self.warm_logs.append(observed)
                self.m[:] = 0.
                self.m[0] = float(np.median(self.warm_logs))
                self.accepted += 1
            return self._result(np.nan, reference, deviation, threshold, False, 'calibrating', 0.)
        if not mature:
            # Commissioning can begin at a completely different output level.
            # A robust location warmup avoids fitting that jump as seasonality.
            if ratio > 0:
                self.warm_logs.append(observed)
                location = float(np.median(self.warm_logs))
                self.m[:] = 0.
                self.m[0] = location
                self.P = np.diag([.2**2, (5e-5)**2] + [.08**2]*(self.size-2))
                self.errors.clear()
                self.errors.extend(np.asarray(self.warm_logs)-location)
                self.accepted += 1
            return self._result(float(ratio), reference, deviation, threshold,
                                False, 'warmup', 1. if ratio > 0 else 0.)
        low = mature and deviation < -threshold
        if c.recovery_confirm_observations > 1 and self.low_run:
            # An episode remains quarantined through its moderately low tail.
            # Require several measurements near the seasonal reference to end.
            if deviation < np.log1p(-c.exit_drop_fraction):
                low = True
                self.recovery_run = 0
            else:
                self.recovery_run += 1
                if self.recovery_run >= c.recovery_confirm_observations:
                    self.low_run = 0
                    self.low_errors.clear()
                    self.recovery_run = 0
        high = mature and deviation > threshold
        repaired = False
        corrected = float(ratio)
        status = 'warmup' if not mature else 'accepted'
        weight = 1.
        if low:
            self.high_run = 0
            self.high_errors.clear()
            self.low_run += 1
            self.low_errors.append(innovation)
            if self.low_run <= c.max_repair_observations:
                # Freeze ALL states during quarantined lows, including season.
                corrected = reference
                repaired = True
                status = 'transient_low_repaired'
                weight = 0.
            else:
                # A sustained low is unresolved, not proof of physical failure.
                # Release raw output and adjust level, preserving season/slope.
                self.m[0] += float(np.median(self.low_errors))
                self.P[0, 0] += scale**2
                self.errors.clear()
                status = 'persistent_low_released'
                self.low_run = 0
                self.low_errors.clear()
                self.recovery_run = 0
        elif high:
            # Large positive events do not bias the next downward reference.
            # Preserve raw output; this filter repairs downward anomalies only.
            status = 'high_unmodeled'
            weight = 0.
            if c.recovery_confirm_observations == 1:
                self.low_run = 0
                self.low_errors.clear()
            self.high_run += 1
            self.high_errors.append(innovation)
            if self.high_run > c.max_repair_observations:
                self.m[0] += float(np.median(self.high_errors))
                self.P[0, 0] += scale**2
                self.errors.clear()
                self.high_run = 0
                self.high_errors.clear()
                status = 'persistent_high_released'
                weight = 1.
        else:
            if c.recovery_confirm_observations == 1:
                self.low_run = 0
                self.low_errors.clear()
            elif self.low_run:
                # Return recovered measurements unchanged while confirmation
                # is pending; avoid teaching the model the event's low tail.
                status = 'recovery_pending'
                weight = 0.
            self.high_run = 0
            self.high_errors.clear()
        if weight > 0:
            innovation = observed-float(H@self.m)
            weight = min(1., 2.5*scale/max(abs(innovation), 1e-12))
            R = scale**2/weight**2
            K = (self.P@H)/(float(H@self.P@H)+R)
            self.m += K*innovation
            A = np.eye(self.size)-np.outer(K, H)
            self.P = A@self.P@A.T + np.outer(K, K)*R
            self.P = (self.P+self.P.T)/2
            self.errors.append(innovation)
            self.accepted += 1
        return self._result(corrected, reference, deviation, threshold,
                            repaired, status, weight)

    def _result(self, corrected, reference, deviation, threshold, repaired, status, weight):
        return dict(ratio_filtered=corrected, reference_ratio=reference,
                    deviation_log=deviation, threshold_log=threshold,
                    repaired=repaired, status=status, model_weight=weight,
                    low_run=self.low_run, recovery_run=self.recovery_run,
                    persistent_low_warning=(self.low_run >= self.config.persistent_warning_observations
                                            or status == 'persistent_low_released'),
                    calibration_ready=self.season_calibrated,
                    trend_ratio=float(np.exp(self.m[0])) if self.initialized else np.nan,
                    slope_log_per_day=float(self.m[1]) if self.initialized else np.nan)

    def state_dict(self):
        """JSON-compatible deployment checkpoint; NaNs are not stored."""
        return dict(config=asdict(self.config), m=self.m.tolist(), P=self.P.tolist(),
                    day=self.day, initialized=self.initialized, accepted=self.accepted,
                    low_run=self.low_run, high_run=self.high_run, recovery_run=self.recovery_run,
                    missing_run=self.missing_run,
                    errors=list(self.errors), low_errors=list(self.low_errors), high_errors=list(self.high_errors),
                    warm_logs=list(self.warm_logs), season_calibrated=self.season_calibrated,
                    calibration_logs=list(self.calibration_logs))

    @classmethod
    def from_state_dict(cls, state):
        out = cls(PowerFilterConfig(**state['config']))
        out.m = np.asarray(state['m'], float)
        out.P = np.asarray(state['P'], float)
        for key in ('day', 'initialized', 'accepted', 'low_run', 'high_run', 'missing_run'):
            setattr(out, key, state[key])
        out.recovery_run = state.get('recovery_run', 0)
        out.season_calibrated = state.get('season_calibrated', out.season_calibrated)
        out.calibration_logs.extend(state.get('calibration_logs', []))
        out.errors.extend(state['errors'])
        out.low_errors.extend(state['low_errors'])
        out.high_errors.extend(state['high_errors'])
        out.warm_logs.extend(state['warm_logs'])
        return out


def filter_daily_power(daily, config=None):
    """Repair daily output sums on matched, valid weather timestamps.

    Required: DatetimeIndex; Active_Power and p_dc_weather (both daily SUMS
    at a constant cadence, or both energy). Run after closing each local day.
    Gaps are inserted as NaN; no interpolation. Input archive's filtered columns
    and ratio are ignored. Daily model is independent of installed array size.
    """
    if not isinstance(daily.index, pd.DatetimeIndex):
        raise TypeError('Daily DatetimeIndex required')
    if not daily.index.is_unique or not daily.index.is_monotonic_increasing:
        raise ValueError('Daily timestamps must be unique and sorted')
    if not daily.index.equals(daily.index.normalize()):
        raise ValueError('Daily timestamps must be local midnight labels')
    if len(daily) == 0:
        raise ValueError('Empty daily input')
    idx = pd.date_range(daily.index[0], daily.index[-1], freq='D')
    data = daily.reindex(idx).copy()
    power = pd.to_numeric(data.Active_Power, errors='coerce')
    expected = pd.to_numeric(data.p_dc_weather, errors='coerce')
    valid = np.isfinite(power)&np.isfinite(expected)&(power >= 0)&(expected > 0)
    ratios = (power/expected).where(valid)
    model = CausalPowerFilter(config)
    output = pd.DataFrame([model.step(v) for v in ratios], index=idx)
    output['ratio_raw'] = ratios
    output['active_raw'] = power.where(valid)
    output['active_filtered'] = output.ratio_filtered*expected.where(valid)
    output['expected_power_sum'] = expected.where(valid)
    output['added_power_sum'] = output.active_filtered-output.active_raw
    output['available_at'] = output.index + pd.DateOffset(days=1)
    return output


def weekly_power_indices(filtered, denominator=None):
    """Closed-week raw/corrected ratios with one shared denominator.

    A TMY denominator may be supplied only when computed on exactly the same
    valid timestamps. Weekly validity/sample count masks belong to the caller.
    W-SUN labels are published after week close, not on the label's midnight.
    """
    daily = filtered[['active_raw', 'active_filtered', 'expected_power_sum',
                      'added_power_sum']]
    week = daily.resample('W-SUN').sum(min_count=1)
    den = week.expected_power_sum if denominator is None else denominator.reindex(week.index)
    den = den.where(np.isfinite(den)&(den > 0))
    week['wcpr_raw'] = week.active_raw/den
    week['wcpr_filtered'] = week.active_filtered/den
    # A partly calibrated week must not divide a partial numerator by the full
    # denominator and create a spurious low at the filter's publication boundary.
    unavailable = filtered.active_raw.notna()&~filtered.calibration_ready
    week['calibration_ready'] = ~unavailable.resample('W-SUN').max()
    week.loc[~week.calibration_ready, ['active_filtered', 'wcpr_filtered', 'added_power_sum']] = np.nan
    week['repaired_days'] = filtered.repaired.resample('W-SUN').sum()
    week['persistent_low_warning'] = filtered.persistent_low_warning.resample('W-SUN').max()
    week['correction_fraction'] = week.added_power_sum/week.active_filtered.where(week.active_filtered > 0)
    week['available_at'] = week.index + pd.DateOffset(days=1)
    return week
