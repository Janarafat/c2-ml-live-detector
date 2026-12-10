"""
live_alert.py
=============
Live C2 alerting engine — tails Zeek conn.log and emits structured alerts.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import time
from pathlib import Path

import pandas as pd

from testing.src.c2_model_predictor import C2LivePredictor
from testing.src.mitre_mapper import infer_technique
from testing.src.zeek_live_features import BeaconConfig, BeaconTracker, read_zeek_log_incremental


_BLOCKED_SERVICES = frozenset({"ntp", "dhcp", "krb", "kerberos", "ldap", "mdns"})
_BLOCKED_PORTS    = frozenset({
    "67", "68",    # DHCP
    "5353",        # mDNS
    "1900",        # SSDP / UPnP
    "137", "138", "139",  # NetBIOS
    "123",         # NTP
    "8501",        # Streamlit dashboard / self-observation noise
})
_C2_CANDIDATE_SERVICES = frozenset({"http", "ssl", "tls", "dns", "ftp", "smtp", "imap"})
_C2_CANDIDATE_PORTS    = frozenset({
    "53", "80", "443", "8000", "8080", "8443",
    "4444", "1337", "6667", "6668",   # common C2 ports
    "4443", "8888", "9090",
})


def is_candidate_flow(row: pd.Series) -> bool:
    proto   = str(row.get("proto",     "") or "").lower()
    service = str(row.get("service",   "") or "").lower()
    dport   = str(row.get("id.resp_p", "") or "")

    if proto not in {"tcp", "udp"}:
        return False
    if service in _BLOCKED_SERVICES:
        return False
    if dport in _BLOCKED_PORTS:
        return False
    if service in _C2_CANDIDATE_SERVICES:
        return True
    return dport in _C2_CANDIDATE_PORTS

def _zeek_ts_to_utc(row: pd.Series) -> str:
    """Convert Zeek ts float → UTC ISO-8601 string.  Falls back to now()."""
    ts_raw = row.get("ts", None)
    if ts_raw not in (None, "-", "", "None"):
        try:
            dt = datetime.datetime.utcfromtimestamp(float(ts_raw))
            return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        except (ValueError, OSError, OverflowError):
            pass
    return datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")

def classify_detection(
    row:                  pd.Series,
    beacon_match:         bool,
    beacon_reason:        str,
    ml_threshold:         float,
    ml_support_threshold: float,
) -> dict:
    prediction = int(row.get("prediction", 0))
    confidence = float(row.get("confidence", 0))
    ml_high    = prediction == 1 and confidence >= ml_threshold
    ml_support = prediction == 1 and confidence >= ml_support_threshold

    if ml_high:
        return {
            "status":       "alert",
            "alert_type":   "ml_high",
            "severity":     "high",
            "reason":       f"High-confidence ML C2 prediction confidence={confidence:.3f}",
            "ml_match":     True,
            "beacon_match": beacon_match,
        }

    if ml_support and beacon_match:
        return {
            "status":       "alert",
            "alert_type":   "ml_beacon",
            "severity":     "medium",
            "reason":       f"ML-supported beaconing confidence={confidence:.3f}; {beacon_reason}",
            "ml_match":     True,
            "beacon_match": True,
        }

    if beacon_match:
        return {
            "status":       "alert",
            "alert_type":   "beacon_only",
            "severity":     "low",
            "reason":       beacon_reason,
            "ml_match":     False,
            "beacon_match": True,
        }

    return {
        "status":       "observed",
        "alert_type":   "observed",
        "severity":     "none",
        "reason":       beacon_reason,
        "ml_match":     False,
        "beacon_match": False,
    }

_FEATURE_SOURCE = "Zeek conn.log — Zeek-compatible feature subset"


def alert_record(row: pd.Series, detection: dict, flow_count: int) -> dict:
    src_ip     = str(row.get("id.orig_h", "N/A"))
    dst_ip     = str(row.get("id.resp_h", "N/A"))
    tech_id, tech_name = infer_technique(row)

    return {
        "timestamp":            _zeek_ts_to_utc(row),
        "src_ip":               src_ip,
        "src_port":             str(row.get("id.orig_p", "N/A")),
        "dst_ip":               dst_ip,
        "dst_port":             str(row.get("id.resp_p", "N/A")),
        "protocol":             str(row.get("proto",   "N/A")),
        "service":              str(row.get("service", "N/A")),
        "prediction":           int(row.get("prediction", 0)),
        "confidence":           round(float(row.get("confidence", 0)), 4),
        "alert_type":           detection["alert_type"],
        "severity":             detection["severity"],
        "reason":               detection["reason"],
        "mitre_technique_id":   tech_id,
        "mitre_technique_name": tech_name,
        "flows_seen":           flow_count,
        "feature_source":       _FEATURE_SOURCE,
    }


def prediction_record(row: pd.Series, detection: dict, flow_count: int) -> dict:
    src_ip = str(row.get("id.orig_h", "N/A"))
    dst_ip = str(row.get("id.resp_h", "N/A"))
    tech_id, tech_name = infer_technique(row)

    return {
        "timestamp":            _zeek_ts_to_utc(row),
        "src_ip":               src_ip,
        "src_port":             str(row.get("id.orig_p", "N/A")),
        "dst_ip":               dst_ip,
        "dst_port":             str(row.get("id.resp_p", "N/A")),
        "protocol":             str(row.get("proto",   "N/A")),
        "service":              str(row.get("service", "N/A")),
        "prediction":           int(row.get("prediction", 0)),
        "confidence":           round(float(row.get("confidence", 0)), 4),
        "status":               detection["status"],
        "alert_type":           detection["alert_type"],
        "severity":             detection["severity"],
        "ml_match":             detection["ml_match"],
        "beacon_match":         detection["beacon_match"],
        "reason":               detection["reason"],
        "mitre_technique_id":   tech_id,
        "mitre_technique_name": tech_name,
        "flows_seen":           flow_count,
        "feature_source":       _FEATURE_SOURCE,
    }

def append_csv(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(record.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(record)


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")

def run_live_detector(
    conn_log:             Path,
    alerts_csv:           Path,
    alerts_jsonl:         Path,
    predictions_csv:      Path,
    poll_seconds:         float,
    ml_threshold:         float,
    ml_support_threshold: float,
    beacon_cfg:           BeaconConfig,
    start_at_end:         bool = False,
) -> None:
    predictor      = C2LivePredictor()
    beacon_tracker = BeaconTracker(config=beacon_cfg)

    print("=" * 60)
    print("C2 Live Detector  —  started")
    print(f"  Watching   : {conn_log}")
    print(f"  Model      : {predictor.model_path}")
    print(f"  Features   : {predictor.features_path}  ({len(predictor.features)} features)")
    print(f"  ML thresh  : {ml_threshold}  (support: {ml_support_threshold})")
    print(f"  Beacon cfg : fast≥{beacon_cfg.fast_min_count}@≤{beacon_cfg.fast_max_avg_s}s  "
          f"slow≥{beacon_cfg.slow_min_count}")
    print("=" * 60)

    byte_offset:   int               = conn_log.stat().st_size if start_at_end and conn_log.exists() else 0
    known_fields:  list[str] | None  = None

    while True:
        try:
            new_rows, byte_offset, known_fields = read_zeek_log_incremental(
                conn_log, byte_offset, known_fields
            )

            if new_rows.empty:
                time.sleep(poll_seconds)
                continue

            predictions = predictor.predict_zeek_rows(new_rows)

            for _, row in predictions.iterrows():
                if not is_candidate_flow(row):
                    continue

                beacon_match, beacon_reason, flow_count = beacon_tracker.update(row)
                detection = classify_detection(
                    row, beacon_match, beacon_reason,
                    ml_threshold, ml_support_threshold,
                )

                src  = row.get("id.orig_h", "N/A")
                dst  = row.get("id.resp_h", "N/A")
                dpt  = row.get("id.resp_p", "N/A")
                pred = int(row.get("prediction", 0))
                conf = float(row.get("confidence", 0))
                sev  = detection["severity"]
                tag  = f"[{sev.upper():6s}]" if sev != "none" else "[      ]"

                print(
                    f"{tag} {src} → {dst}:{dpt} "
                    f"ml={pred} conf={conf:.3f} | {beacon_reason}"
                )

                append_csv(predictions_csv, prediction_record(row, detection, flow_count))

                if detection["status"] == "alert":
                    rec = alert_record(row, detection, flow_count)
                    append_csv(alerts_csv, rec)
                    append_jsonl(alerts_jsonl, rec)
                    print(f"\n{'─'*60}")
                    print(f"  ALERT  {detection['alert_type'].upper()}  "
                          f"severity={detection['severity']}")
                    print(f"  {rec['mitre_technique_id']} — {rec['mitre_technique_name']}")
                    print(f"  src: {rec['src_ip']}:{rec['src_port']}")
                    print(f"  dst: {rec['dst_ip']}:{rec['dst_port']}")
                    print(f"  {rec['reason']}")
                    print(f"{'─'*60}\n")

            time.sleep(poll_seconds)

        except KeyboardInterrupt:
            print("\nStopping live detector.")
            break
        except Exception as exc:
            print(f"[ERROR] {exc}")
            time.sleep(poll_seconds)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _beacon_config_from_args(args: argparse.Namespace) -> BeaconConfig:
    return BeaconConfig(
        fast_min_count = args.beacon_fast_min_count,
        fast_max_avg_s = args.beacon_fast_max_avg,
        fast_std_ratio = args.beacon_fast_std_ratio,
        slow_min_count = args.beacon_slow_min_count,
        slow_std_ratio = args.beacon_slow_std_ratio,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Live C2 alerting from Zeek conn.log + trained ML model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--conn-log",        default="testing/zeek-logs/conn.log", type=Path)
    parser.add_argument("--alerts-csv",      default="testing/reports/live_alerts.csv",    type=Path)
    parser.add_argument("--alerts-jsonl",    default="testing/reports/live_alerts.jsonl",  type=Path)
    parser.add_argument("--predictions-csv", default="testing/reports/live_predictions.csv", type=Path)
    parser.add_argument("--poll-seconds",    default=2.0,  type=float)
    parser.add_argument("--ml-threshold",    default=0.60, type=float,
                        help="Confidence >= this → ml_high alert")
    parser.add_argument("--ml-support-threshold", default=0.50, type=float,
                        help="Confidence >= this (with beacon) → ml_beacon alert")
    # Beacon tuning
    parser.add_argument("--beacon-fast-min-count", default=8,    type=int)
    parser.add_argument("--beacon-fast-max-avg",   default=30.0, type=float,
                        help="Max average interval (s) for fast-beacon gate")
    parser.add_argument("--beacon-fast-std-ratio", default=0.35, type=float)
    parser.add_argument("--beacon-slow-min-count", default=20,   type=int,
                        help="Min connections for slow-beacon gate (catches 60 s+ beacons)")
    parser.add_argument("--beacon-slow-std-ratio", default=0.25, type=float)
    parser.add_argument("--start-at-end", action="store_true",
                        help="Ignore existing conn.log rows and process only newly appended rows")

    args = parser.parse_args()
    run_live_detector(
        conn_log             = args.conn_log,
        alerts_csv           = args.alerts_csv,
        alerts_jsonl         = args.alerts_jsonl,
        predictions_csv      = args.predictions_csv,
        poll_seconds         = args.poll_seconds,
        ml_threshold         = args.ml_threshold,
        ml_support_threshold = args.ml_support_threshold,
        beacon_cfg           = _beacon_config_from_args(args),
        start_at_end         = args.start_at_end,
    )


if __name__ == "__main__":
    main()
