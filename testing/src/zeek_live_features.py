"""
zeek_live_features.py
=====================
Zeek conn.log parser and live feature adapter.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd
# ---------------------------------------------------------------------------

def read_zeek_log(path: str | Path) -> pd.DataFrame:
    """Parse a Zeek TSV log into a DataFrame.  Handles #separator and #fields."""
    path = Path(path)
    separator = "\t"
    fields:   list[str] | None = None
    rows:     list[list[str]] = []

    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            line = raw_line.rstrip("\n")
            if not line:
                continue

            if line.startswith("#separator"):
                parts = line.split(maxsplit=1)
                if len(parts) == 2:
                    separator = "\t" if parts[1] == r"\x09" else parts[1]
                continue

            if line.startswith("#fields"):
                fields = line.split(separator)[1:]
                if len(fields) == 1:          # fall back to whitespace split
                    fields = line.split()[1:]
                continue

            if line.startswith("#"):
                continue

            if fields is None:
                raise ValueError(f"Could not find #fields line in {path}")

            parts = line.split(separator)
            if len(parts) == 1:
                parts = line.split()
            if len(parts) == len(fields):
                rows.append(parts)

    if fields is None:
        raise ValueError(f"Could not find #fields line in {path}")

    return pd.DataFrame(rows, columns=fields)



def read_zeek_log_incremental(
    path: str | Path,
    byte_offset: int,
    known_fields: Optional[list[str]],
) -> tuple[pd.DataFrame, int, list[str] | None]:
    """
    Read only the bytes added since `byte_offset`.

    Returns
    -------
    (new_rows_df, new_byte_offset, updated_fields)

    If the file was rotated (file size < byte_offset) the offset resets to 0
    and the file is re-read from scratch so the #fields header is recaptured.
    """
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(), byte_offset, known_fields

    file_size = path.stat().st_size
    if file_size < byte_offset:
        # Log rotation detected — restart from the beginning
        byte_offset = 0
        known_fields = None

    separator = "\t"
    fields = known_fields
    rows: list[list[str]] = []

    with path.open("r", encoding="utf-8", errors="replace") as fh:
        # Scan the header block even when seeking ahead so we always have fields
        if fields is None:
            while True:
                raw_line = fh.readline()
                if not raw_line:
                    break
                line = raw_line.rstrip("\n")
                if line.startswith("#separator"):
                    parts = line.split(maxsplit=1)
                    if len(parts) == 2:
                        separator = "\t" if parts[1] == r"\x09" else parts[1]
                elif line.startswith("#fields"):
                    fields = line.split(separator)[1:]
                    if len(fields) == 1:
                        fields = line.split()[1:]
                    break
            # Now jump to the saved offset so we don't re-process old data rows
            if byte_offset > fh.tell():
                fh.seek(byte_offset)
        else:
            fh.seek(byte_offset)

        while True:
            raw_line = fh.readline()
            if not raw_line:
                break
            line = raw_line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            if fields is None:
                continue
            parts = line.split(separator)
            if len(parts) == 1:
                parts = line.split()
            if len(parts) == len(fields):
                rows.append(parts)

        new_offset = fh.tell()

    df = pd.DataFrame(rows, columns=fields) if (
        rows and fields) else pd.DataFrame()
    return df, new_offset, fields


# ---------------------------------------------------------------------------
# Feature adapter
# ---------------------------------------------------------------------------

def _numeric(series: pd.Series, default: float = 0.0) -> pd.Series:
    return pd.to_numeric(
        series.replace("-", default), errors="coerce"
    ).fillna(default)


def _conn_state_flag(conn_state: pd.Series, char: str) -> pd.Series:
    """Return 1.0 where conn_state string contains char, else 0.0."""
    return conn_state.str.upper().str.contains(char, regex=False).astype(float)


def zeek_rows_to_model_features(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """
    Convert Zeek conn.log rows to model-compatible feature vectors.

    This is a compatibility adapter for the Zeek-compatible feature subset.
    All computations are fully vectorised — no Python-level row iteration.

    Notes
    -----
    Zeek conn.log provides:  duration, orig_pkts, resp_pkts, orig_bytes,
                              resp_bytes, id.orig_p, id.resp_p, conn_state.
    Everything else is derived from these eight columns.
    """
    if df.empty:
        return pd.DataFrame(columns=features)

    w = df.copy()
    for col in ["duration", "orig_pkts", "resp_pkts",
                "orig_bytes", "resp_bytes", "id.orig_p", "id.resp_p"]:
        if col not in w.columns:
            w[col] = 0.0
        w[col] = _numeric(w[col])

    if "conn_state" not in w.columns:
        w["conn_state"] = ""

    fwd_pkts = w["orig_pkts"]
    bwd_pkts = w["resp_pkts"]
    fwd_bytes = w["orig_bytes"]
    bwd_bytes = w["resp_bytes"]
    total_pkts = fwd_pkts + bwd_pkts
    total_bytes = fwd_bytes + bwd_bytes
    dur_sec = w["duration"].clip(lower=0.001)
    dur_us = dur_sec * 1_000_000

    avg_fwd = (fwd_bytes / fwd_pkts.replace(0, float("nan"))).fillna(0.0)
    avg_bwd = (bwd_bytes / bwd_pkts.replace(0, float("nan"))).fillna(0.0)
    avg_pkt = (total_bytes / total_pkts.replace(0, float("nan"))).fillna(0.0)

    # Use the smallest non-zero directional average; if both are 0, return 0.
    pkt_len_min_vals = pd.concat(
        [avg_fwd.rename("fwd"), avg_bwd.rename("bwd")], axis=1
    ).replace(0.0, float("nan")).min(axis=1).fillna(0.0)

    conn_state = w["conn_state"]

    out = pd.DataFrame(
        0.0, index=w.index, columns=features, dtype=float
    )

    col_map: dict[str, pd.Series] = {
        "Src Port":        w["id.orig_p"],
        "Dst Port":        w["id.resp_p"],
        "Flow Duration":   dur_us,
        "Tot Fwd Pkts":    fwd_pkts,
        "Tot Bwd Pkts":    bwd_pkts,
        "TotLen Fwd Pkts": fwd_bytes,
        "TotLen Bwd Pkts": bwd_bytes,
        # Packet length features (approximated from per-flow averages)
        "Fwd Pkt Len Max":  avg_fwd,
        "Fwd Pkt Len Min":  avg_fwd,
        "Fwd Pkt Len Mean": avg_fwd,
        "Fwd Seg Size Avg": avg_fwd,
        "Bwd Pkt Len Max":  avg_bwd,
        "Bwd Pkt Len Min":  avg_bwd,
        "Bwd Pkt Len Mean": avg_bwd,
        "Bwd Seg Size Avg": avg_bwd,
        "Pkt Len Max":      pd.concat([avg_fwd, avg_bwd], axis=1).max(axis=1),
        "Pkt Len Min":      pkt_len_min_vals,
        "Pkt Len Mean":     avg_pkt,
        "Pkt Size Avg":     avg_pkt,
        # Rate features
        "Flow Byts/s": total_bytes / dur_sec,
        "Flow Pkts/s": total_pkts / dur_sec,
        "Fwd Pkts/s":  fwd_pkts / dur_sec,
        "Bwd Pkts/s":  bwd_pkts / dur_sec,
        # Ratio
        "Down/Up Ratio": bwd_pkts / (fwd_pkts + 1),
        # Subflow features (Zeek conn = single subflow)
        "Subflow Fwd Pkts": fwd_pkts,
        "Subflow Fwd Byts": fwd_bytes,
        "Subflow Bwd Pkts": bwd_pkts,
        "Subflow Bwd Byts": bwd_bytes,
        # TCP flag approximations from Zeek conn_state
        # conn_state letters: S=SYN, F=FIN, R=RST, A=ack seen
        "SYN Flag Cnt": _conn_state_flag(conn_state, "S"),
        "FIN Flag Cnt": _conn_state_flag(conn_state, "F"),
        "RST Flag Cnt": _conn_state_flag(conn_state, "R"),
        "ACK Flag Cnt": _conn_state_flag(conn_state, "A"),
    }

    for col_name, series in col_map.items():
        if col_name in out.columns:
            out[col_name] = series.values

    # Replace any infinities that slipped through rate calculations
    out.replace([float("inf"), float("-inf")], 0.0, inplace=True)
    return out.reset_index(drop=True)


@dataclass
class BeaconConfig:
    """
    Tunable thresholds for the beacon detector.

    Fast beaconing  : count >= fast_min_count AND avg_interval <= fast_max_avg_s
                      AND std_interval <= max(fast_std_floor, avg * fast_std_ratio)
    Slow beaconing  : count >= slow_min_count AND
                      std_interval <= max(slow_std_floor, avg * slow_std_ratio)
    (slow path has no upper bound on avg_interval, so 5-minute beacons are caught
     once 30+ connections are seen)
    """
    # Fast beacon gate
    fast_min_count:   int = 8
    fast_max_avg_s:   float = 30.0   # raised from 10s to catch mid-rate beacons
    fast_std_ratio:   float = 0.35
    fast_std_floor:   float = 2.0
    # Slow beacon gate
    slow_min_count:   int = 20     # lowered from 30 for earlier slow-beacon detection
    slow_std_ratio:   float = 0.25
    slow_std_floor:   float = 5.0


class BeaconTracker:
    """
    Tracks per-flow-tuple connection timestamps to detect periodic beaconing.

    Flow tuple: (src_ip, dst_ip, dst_port, proto)
    Src port is intentionally excluded — TCP ephemeral ports change each connection.
    """

    def __init__(
        self,
        max_history: int = 100,
        config: BeaconConfig | None = None,
    ) -> None:
        self.history: dict[tuple[str, str, str, str], deque[float]] = defaultdict(
            lambda: deque(maxlen=max_history)
        )
        self.cfg = config or BeaconConfig()

    def update(self, row: pd.Series) -> tuple[bool, str, int]:
        """
        Record a new connection and return (is_beacon, reason, count).

        is_beacon is True when periodic behaviour is detected.
        reason    is a human-readable string explaining the decision.
        count     is the number of connections seen for this flow tuple.
        """
        src = str(row.get("id.orig_h", ""))
        dst = str(row.get("id.resp_h", ""))
        dport = str(row.get("id.resp_p", ""))
        proto = str(row.get("proto", ""))
        ts = float(row.get("ts", 0) or 0)
        key = (src, dst, dport, proto)

        self.history[key].append(ts)
        # Zeek may flush completed connections slightly out of timestamp order,
        # especially when long-lived dashboard/WebSocket flows close later.
        # Beacon intervals must be based on chronological event time.
        times = sorted(self.history[key])
        count = len(times)

        if count < 4:
            return False, "not enough repeated flows", count

        intervals = [
            times[i] - times[i - 1]
            for i in range(1, len(times))
            if times[i] >= times[i - 1]
        ]
        if not intervals:
            return False, "not enough chronological repeated flows", count
        avg = sum(intervals) / len(intervals)
        variance = sum((v - avg) ** 2 for v in intervals) / len(intervals)
        std = variance ** 0.5

        cfg = self.cfg

        # Fast beaconing check
        if (count >= cfg.fast_min_count
                and avg <= cfg.fast_max_avg_s
                and std <= max(cfg.fast_std_floor, avg * cfg.fast_std_ratio)):
            return (
                True,
                f"regular beaconing avg={avg:.2f}s std={std:.2f}s count={count}",
                count,
            )

        if (count >= cfg.slow_min_count
                and std <= max(cfg.slow_std_floor, avg * cfg.slow_std_ratio)):
            return (
                True,
                f"slow periodic beaconing avg={avg:.2f}s std={std:.2f}s count={count}",
                count,
            )

        return (
            False,
            f"repeated flow avg={avg:.2f}s std={std:.2f}s count={count}",
            count,
        )
