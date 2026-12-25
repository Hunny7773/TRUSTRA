"""
TRUSTRA Synthetic Behavioral Dataset Generator v2.

Produces diverse, reproducible, versioned organizational activity with:
- 50+ heterogeneous user personas (roles, schedules, IANA timezones, work modes, devices, locations)
- Realistic imbalanced event-type frequencies (password_change / privilege_escalation are rare)
- Legitimate benign deviations (travel, late-night work, new device, occasional failed login)
- Diverse overlapping anomalous scenarios (auth bursts, ATO, unusual devices, unexpected locations,
  activity bursts, privilege changes, sensitive access anomalies, suspicious session logouts)
- Strict provenance fields (event_id, scenario, generator_version, seed, user_timezone)
  kept separate from the ML feature matrix.
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

GENERATOR_VERSION = "synthetic_v2.0"

EVENT_TYPES = (
    "login",
    "logout",
    "file_access",
    "api_call",
    "profile_update",
    "password_change",
    "privilege_escalation",
)

ROLE_EVENT_WEIGHTS: dict[str, list[float]] = {
    "engineer":  [0.24, 0.22, 0.16, 0.28, 0.06, 0.02, 0.02],
    "sales":     [0.30, 0.28, 0.22, 0.10, 0.07, 0.02, 0.01],
    "finance":   [0.28, 0.26, 0.30, 0.06, 0.06, 0.03, 0.01],
    "support":   [0.26, 0.24, 0.18, 0.22, 0.07, 0.02, 0.01],
    "admin":     [0.22, 0.18, 0.18, 0.24, 0.06, 0.03, 0.09],
    "executive": [0.32, 0.30, 0.24, 0.05, 0.06, 0.02, 0.01],
}

CITY_TIMEZONES: tuple[tuple[str, str], ...] = (
    ("New York", "America/New_York"),
    ("San Francisco", "America/Los_Angeles"),
    ("London", "Europe/London"),
    ("Berlin", "Europe/Berlin"),
    ("Mumbai", "Asia/Kolkata"),
    ("Bangalore", "Asia/Kolkata"),
    ("Ahmedabad", "Asia/Kolkata"),
    ("Singapore", "Asia/Singapore"),
    ("Tokyo", "Asia/Tokyo"),
    ("Sydney", "Australia/Sydney"),
)

SCHEDULES: tuple[tuple[int, int], ...] = (
    (8, 17),
    (9, 18),
    (10, 19),
    (7, 16),
    (13, 22),
)

WORK_MODES = ("office", "hybrid", "remote")

ANOMALY_SCENARIOS = (
    "repeated_auth_failure",
    "account_takeover",
    "unusual_device_sequence",
    "unexpected_location",
    "activity_burst",
    "privilege_account_change",
    "sensitive_access_anomaly",
    "suspicious_session_logout",
)


@dataclass(frozen=True)
class UserPersona:
    user_id: str
    role: str
    timezone_name: str
    primary_location: str
    secondary_location: str
    work_mode: str
    shift_start: int
    shift_end: int
    devices: tuple[str, ...]
    normal_fail_rate: float
    benign_late_rate: float
    benign_travel_rate: float
    benign_new_device_rate: float


def build_personas(num_users: int, seed: int = 2026) -> list[UserPersona]:
    rng = random.Random(seed)
    roles = list(ROLE_EVENT_WEIGHTS.keys())
    personas: list[UserPersona] = []
    for idx in range(num_users):
        uid = f"synth_u{idx + 1:03d}"
        role = roles[idx % len(roles)]
        primary_loc, tz_name = CITY_TIMEZONES[idx % len(CITY_TIMEZONES)]
        other_locs = [c for c, _ in CITY_TIMEZONES if c != primary_loc]
        secondary_loc = rng.choice(other_locs)
        work_mode = rng.choice(WORK_MODES)
        shift_start, shift_end = rng.choice(SCHEDULES)
        num_devices = rng.randint(1, 3)
        devices = tuple(f"{uid}_dev_{d + 1:02d}" for d in range(num_devices))
        personas.append(
            UserPersona(
                user_id=uid,
                role=role,
                timezone_name=tz_name,
                primary_location=primary_loc,
                secondary_location=secondary_loc,
                work_mode=work_mode,
                shift_start=shift_start,
                shift_end=shift_end,
                devices=devices,
                normal_fail_rate=rng.uniform(0.03, 0.08),
                benign_late_rate=rng.uniform(0.04, 0.10),
                benign_travel_rate=rng.uniform(0.02, 0.07),
                benign_new_device_rate=rng.uniform(0.01, 0.04),
            )
        )
    return personas


def _local_to_utc(day_dt: datetime, local_hour: int, minute: int, second: int, tz_name: str) -> datetime:
    tz = ZoneInfo(tz_name)
    local_dt = datetime(
        day_dt.year, day_dt.month, day_dt.day, local_hour % 24, minute % 60, second % 60, tzinfo=tz
    )
    return local_dt.astimezone(timezone.utc)


def _event_id(seed: int, user_id: str, seq: int, ts_iso: str) -> str:
    digest = hashlib.sha256(f"{GENERATOR_VERSION}:{seed}:{user_id}:{seq}:{ts_iso}".encode("utf-8")).hexdigest()[:16]
    return f"v2-{user_id}-{seq:04d}-{digest}"


def _make_record(
    persona: UserPersona,
    *,
    seed: int,
    seq: int,
    ts_utc: datetime,
    event_type: str,
    device_id: str,
    location: str,
    success: bool,
    is_anomalous: bool,
    scenario: str,
) -> dict[str, object]:
    ts_iso = ts_utc.isoformat()
    return {
        "event_id": _event_id(seed, persona.user_id, seq, ts_iso),
        "user_id": persona.user_id,
        "timestamp": ts_iso,
        "user_timezone": persona.timezone_name,
        "role": persona.role,
        "event_type": event_type,
        "device_id": device_id,
        "location": location,
        "success": success,
        "is_anomalous": bool(is_anomalous),
        "scenario": scenario,
        "generator_version": GENERATOR_VERSION,
        "seed": seed,
    }


def generate_dataset_v2(
    *,
    num_users: int = 60,
    events_per_user: int = 180,
    days: int = 60,
    enrollment_days: int = 21,
    anomalous_ratio: float = 0.08,
    missing_location_rate: float = 0.0,
    seed: int = 2026,
    start_date: datetime | None = None,
) -> tuple[list[dict[str, object]], list[UserPersona]]:
    """Generate a reproducible multi-user, timezone-aware synthetic dataset."""
    if num_users < 10:
        raise ValueError("num_users must be >= 10")
    if events_per_user < 40:
        raise ValueError("events_per_user must be >= 40")
    if not 0.0 < anomalous_ratio < 0.5:
        raise ValueError("anomalous_ratio must be in (0, 0.5)")

    base_date = start_date or datetime(2026, 7, 1, tzinfo=timezone.utc)
    personas = build_personas(num_users, seed=seed)
    all_cities = [c for c, _ in CITY_TIMEZONES]
    records: list[dict[str, object]] = []

    for p_idx, persona in enumerate(personas):
        rng = random.Random(seed + 1000 + p_idx)
        weights = ROLE_EVENT_WEIGHTS[persona.role]
        user_records: list[dict[str, object]] = []
        seq = 0
        recent_normal_times: list[datetime] = []

        # Reserve ~enrollment_days at the start with predominantly normal activity
        # so held-out users have clean baseline enrollment periods.
        target_normal_enroll = max(25, int(events_per_user * (enrollment_days / days)))
        while len(user_records) < events_per_user:
            in_enrollment = len(user_records) < target_normal_enroll
            if in_enrollment:
                day_offset = rng.randint(0, max(0, enrollment_days - 1))
                is_anomalous = False
            else:
                day_offset = rng.randint(enrollment_days, max(enrollment_days, days - 1))
                is_anomalous = rng.random() < anomalous_ratio

            day_dt = base_date + timedelta(days=day_offset)
            unusual_hours = [h for h in range(24) if not (persona.shift_start <= h < persona.shift_end)]
            normal_hours = list(range(persona.shift_start, persona.shift_end))

            # Start from persona's normal baseline
            event_type = rng.choices(EVENT_TYPES, weights=weights, k=1)[0]
            device_id = (
                persona.devices[0]
                if len(persona.devices) == 1
                else rng.choices(persona.devices, weights=[0.75] + [0.25 / (len(persona.devices) - 1)] * (len(persona.devices) - 1), k=1)[0]
            )
            location = (
                persona.primary_location
                if rng.random() < 0.85
                else persona.secondary_location
            )
            local_hour = rng.choice(normal_hours)
            minute = rng.randint(0, 59)
            second = rng.randint(0, 59)
            success = True
            scenario = "normal_routine"

            if not is_anomalous:
                roll = rng.random()
                if event_type == "login" and rng.random() < persona.normal_fail_rate:
                    success = False
                    scenario = "benign_failed_login"
                elif event_type != "login" and rng.random() < 0.015:
                    success = False
                    scenario = "benign_operation_error"
                elif roll < persona.benign_late_rate:
                    local_hour = rng.choice(unusual_hours)
                    scenario = "benign_late_work"
                elif roll < persona.benign_late_rate + persona.benign_travel_rate:
                    unfamiliar = [c for c in all_cities if c not in {persona.primary_location, persona.secondary_location}]
                    location = rng.choice(unfamiliar)
                    scenario = "benign_travel"
                elif roll < persona.benign_late_rate + persona.benign_travel_rate + persona.benign_new_device_rate:
                    device_id = f"{persona.user_id}_dev_legit_{rng.randint(1, 2)}"
                    scenario = "benign_new_device"

                ts_utc = _local_to_utc(day_dt, local_hour, minute, second, persona.timezone_name)
                if missing_location_rate > 0 and rng.random() < missing_location_rate:
                    location = "unknown"
                rec = _make_record(
                    persona,
                    seed=seed,
                    seq=seq,
                    ts_utc=ts_utc,
                    event_type=event_type,
                    device_id=device_id,
                    location=location,
                    success=success,
                    is_anomalous=False,
                    scenario=scenario,
                )
                user_records.append(rec)
                recent_normal_times.append(ts_utc)
                seq += 1
            else:
                scenario = rng.choice(ANOMALY_SCENARIOS)
                unfamiliar_locs = [c for c in all_cities if c not in {persona.primary_location, persona.secondary_location}]
                anom_device = f"{persona.user_id}_dev_untrusted_{rng.randint(1, 5)}"
                ts_utc = _local_to_utc(day_dt, local_hour, minute, second, persona.timezone_name)

                if scenario == "repeated_auth_failure":
                    burst_len = rng.randint(2, 4)
                    for b in range(burst_len):
                        if len(user_records) >= events_per_user:
                            break
                        b_ts = ts_utc + timedelta(seconds=b * rng.randint(20, 90))
                        user_records.append(
                            _make_record(
                                persona,
                                seed=seed,
                                seq=seq,
                                ts_utc=b_ts,
                                event_type="login",
                                device_id=device_id if rng.random() < 0.5 else anom_device,
                                location=location if rng.random() < 0.6 else rng.choice(unfamiliar_locs),
                                success=False,
                                is_anomalous=True,
                                scenario=scenario,
                            )
                        )
                        seq += 1
                elif scenario == "account_takeover":
                    use_unusual_hour = rng.random() < 0.5
                    ts_utc = _local_to_utc(
                        day_dt,
                        rng.choice(unusual_hours) if use_unusual_hour else local_hour,
                        minute,
                        second,
                        persona.timezone_name,
                    )
                    loc = rng.choice(unfamiliar_locs) if rng.random() < 0.7 else location
                    steps = [("login", True), (rng.choice(["password_change", "file_access", "privilege_escalation"]), True)]
                    for step_idx, (ev_type, ok) in enumerate(steps):
                        if len(user_records) >= events_per_user:
                            break
                        user_records.append(
                            _make_record(
                                persona,
                                seed=seed,
                                seq=seq,
                                ts_utc=ts_utc + timedelta(seconds=step_idx * rng.randint(30, 180)),
                                event_type=ev_type,
                                device_id=anom_device,
                                location=loc,
                                success=ok,
                                is_anomalous=True,
                                scenario=scenario,
                            )
                        )
                        seq += 1
                elif scenario == "unusual_device_sequence":
                    # Normal working hours and normal location, only device is unfamiliar
                    user_records.append(
                        _make_record(
                            persona,
                            seed=seed,
                            seq=seq,
                            ts_utc=ts_utc,
                            event_type=rng.choice(["login", "file_access", "api_call", "profile_update"]),
                            device_id=anom_device,
                            location=location,
                            success=rng.random() >= 0.25,
                            is_anomalous=True,
                            scenario=scenario,
                        )
                    )
                    seq += 1
                elif scenario == "unexpected_location":
                    # Normal device and normal working hours, unexpected travel
                    user_records.append(
                        _make_record(
                            persona,
                            seed=seed,
                            seq=seq,
                            ts_utc=ts_utc,
                            event_type=rng.choice(["login", "file_access", "api_call"]),
                            device_id=device_id,
                            location=rng.choice(unfamiliar_locs),
                            success=rng.random() >= 0.2,
                            is_anomalous=True,
                            scenario=scenario,
                        )
                    )
                    seq += 1
                elif scenario == "activity_burst":
                    base_b = recent_normal_times[-1] + timedelta(seconds=rng.randint(15, 60)) if recent_normal_times else ts_utc
                    burst_len = rng.randint(2, 4)
                    for b in range(burst_len):
                        if len(user_records) >= events_per_user:
                            break
                        user_records.append(
                            _make_record(
                                persona,
                                seed=seed,
                                seq=seq,
                                ts_utc=base_b + timedelta(seconds=b * rng.randint(10, 45)),
                                event_type=rng.choice(["file_access", "api_call", "login"]),
                                device_id=device_id,
                                location=location,
                                success=rng.random() >= 0.15,
                                is_anomalous=True,
                                scenario=scenario,
                            )
                        )
                        seq += 1
                elif scenario == "privilege_account_change":
                    user_records.append(
                        _make_record(
                            persona,
                            seed=seed,
                            seq=seq,
                            ts_utc=ts_utc,
                            event_type=rng.choice(["privilege_escalation", "profile_update", "password_change"]),
                            device_id=anom_device if rng.random() < 0.6 else device_id,
                            location=location if rng.random() < 0.6 else rng.choice(unfamiliar_locs),
                            success=rng.random() >= 0.25,
                            is_anomalous=True,
                            scenario=scenario,
                        )
                    )
                    seq += 1
                elif scenario == "sensitive_access_anomaly":
                    ts_utc = _local_to_utc(
                        day_dt,
                        rng.choice(unusual_hours) if rng.random() < 0.55 else local_hour,
                        minute,
                        second,
                        persona.timezone_name,
                    )
                    user_records.append(
                        _make_record(
                            persona,
                            seed=seed,
                            seq=seq,
                            ts_utc=ts_utc,
                            event_type="file_access",
                            device_id=anom_device if rng.random() < 0.5 else device_id,
                            location=location if rng.random() < 0.5 else rng.choice(unfamiliar_locs),
                            success=rng.random() >= 0.15,
                            is_anomalous=True,
                            scenario=scenario,
                        )
                    )
                    seq += 1
                elif scenario == "suspicious_session_logout":
                    user_records.append(
                        _make_record(
                            persona,
                            seed=seed,
                            seq=seq,
                            ts_utc=_local_to_utc(
                                day_dt,
                                rng.choice(unusual_hours) if rng.random() < 0.5 else local_hour,
                                minute,
                                second,
                                persona.timezone_name,
                            ),
                            event_type="logout",
                            device_id=anom_device if rng.random() < 0.65 else device_id,
                            location=rng.choice(unfamiliar_locs) if rng.random() < 0.6 else location,
                            success=True,
                            is_anomalous=True,
                            scenario=scenario,
                        )
                    )
                    seq += 1

        user_records.sort(key=lambda r: (str(r["timestamp"]), str(r["event_id"])))
        records.extend(user_records)

    records.sort(key=lambda r: (str(r["timestamp"]), str(r["user_id"]), str(r["event_id"])))
    return records, personas
