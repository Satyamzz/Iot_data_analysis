"""Build reproducible EDA outputs from the KETI CSV files."""

from __future__ import annotations

import json
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data" / "KETI"
OUTPUT = Path(__file__).resolve().parent
VISUALS = OUTPUT / "visuals"
SENSORS = ["co2", "light", "temp", "humidity", "pir"]
SOURCE_FILES = {
    "co2": "co2.csv",
    "humidity": "humidity.csv",
    "light": "light.csv",
    "pir": "pir.csv",
    "temp": "temperature.csv",
}
COLORS = {
    "ink": "#18324b",
    "muted": "#5c7183",
    "grid": "#d9e2e9",
    "blue": "#2878a5",
    "orange": "#d47935",
    "green": "#4b866b",
}


def load_joined_data() -> tuple[pd.DataFrame, list[dict[str, object]]]:
    room_frames: list[pd.DataFrame] = []
    source_audit: list[dict[str, object]] = []

    for room_dir in sorted(path for path in DATA_ROOT.iterdir() if path.is_dir()):
        full_path = room_dir / "full.csv"
        if full_path.exists():
            full = pd.read_csv(full_path)
            parsed_timestamps = pd.to_datetime(
                full["timestamp"], format="%Y-%m-%d %H:%M:%S", utc=True
            )
            full["ts_min_bignt"] = parsed_timestamps.map(lambda value: int(value.timestamp()))
            full = full.rename(columns={"temperature": "temp"})
            full.insert(0, "room", room_dir.name)
            full.insert(0, "event_ts_min", pd.to_datetime(full["ts_min_bignt"], unit="s", utc=True))
            full = full[["event_ts_min", "ts_min_bignt", "room", "co2", "light", "temp", "humidity", "pir"]]
            counts = {sensor: len(full) for sensor in SENSORS}
            source_audit.append(
                {
                    "room": room_dir.name,
                    **{f"{sensor}_source_rows": count for sensor, count in counts.items()},
                    "joined_rows": len(full),
                    "rows_lost_to_timestamp_inner_join": 0,
                    "source_file": "full.csv",
                }
            )
            room_frames.append(full)
            continue

        room_df: pd.DataFrame | None = None
        sensor_row_counts: dict[str, int] = {}

        for sensor, filename in SOURCE_FILES.items():
            file_path = room_dir / filename
            if not file_path.exists():
                raise FileNotFoundError(f"Required sensor file is missing: {file_path}")

            sensor_df = pd.read_csv(
                file_path,
                header=None,
                names=["ts_min_bignt", sensor],
            )
            sensor_df["ts_min_bignt"] = pd.to_numeric(
                sensor_df["ts_min_bignt"], errors="coerce"
            )
            sensor_df[sensor] = pd.to_numeric(sensor_df[sensor], errors="coerce")
            sensor_row_counts[sensor] = len(sensor_df)
            room_df = (
                sensor_df
                if room_df is None
                else room_df.merge(sensor_df, on="ts_min_bignt", how="inner")
            )

        assert room_df is not None
        room_df["ts_min_bignt"] = room_df["ts_min_bignt"].astype("int64")
        room_df.insert(0, "room", room_dir.name)
        room_df["event_ts_min"] = pd.to_datetime(
            room_df["ts_min_bignt"], unit="s", utc=True
        )
        room_df = room_df[
            ["event_ts_min", "ts_min_bignt", "room", "co2", "light", "temp", "humidity", "pir"]
        ].sort_values("ts_min_bignt")

        source_audit.append(
            {
                "room": room_dir.name,
                **{f"{sensor}_source_rows": count for sensor, count in sensor_row_counts.items()},
                "joined_rows": len(room_df),
                "rows_lost_to_timestamp_inner_join": min(sensor_row_counts.values()) - len(room_df),
            }
        )
        room_frames.append(room_df)

    if not room_frames:
        raise FileNotFoundError(f"No room folders found under {DATA_ROOT}")

    return pd.concat(room_frames, ignore_index=True), source_audit


def write_svg(name: str, contents: str) -> None:
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="900" '
        'viewBox="0 0 1100 900" role="img">'
        '<rect width="1100" height="900" fill="#ffffff"/>'
        f"{contents}</svg>"
    )
    (VISUALS / name).write_text(svg, encoding="utf-8")


def text(x: float, y: float, value: str, size: int = 14, color: str | None = None, anchor: str = "start") -> str:
    color = color or COLORS["ink"]
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="Segoe UI,Arial,sans-serif" '
        f'font-size="{size}" fill="{color}" text-anchor="{anchor}">{escape(value)}</text>'
    )


def sensor_trends_svg(df: pd.DataFrame) -> None:
    parts = [
        text(64, 46, "Sensor readings over time", 25),
        text(64, 70, f"Room data joined on timestamp · {len(df)} complete records", 14, COLORS["muted"]),
    ]
    left, right, top, panel_h, gap = 120, 1040, 110, 132, 20
    labels = {
        "co2": ("CO₂ concentration", "ppm"),
        "light": ("Light", "sensor units"),
        "temp": ("Temperature", "°C"),
        "humidity": ("Humidity", "%"),
        "pir": ("PIR motion sensor", "sensor value · zero means no motion"),
    }

    for index, sensor in enumerate(SENSORS):
        y0 = top + index * (panel_h + gap)
        values = df[sensor].astype(float).tolist()
        low, high = min(values), max(values)
        if high == low:
            low -= 1
            high += 1
        pad = (high - low) * 0.12
        low, high = low - pad, high + pad
        plot_top, plot_bottom = y0 + 20, y0 + 100
        parts.append(text(64, y0 + 18, labels[sensor][0], 16))
        parts.append(text(64, y0 + 38, labels[sensor][1], 12, COLORS["muted"]))

        for tick in range(3):
            y = plot_top + tick * (plot_bottom - plot_top) / 2
            value = high - tick * (high - low) / 2
            parts.append(
                f'<line x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}" '
                f'stroke="{COLORS["grid"]}" stroke-width="1"/>'
            )
            parts.append(text(left - 12, y + 4, f"{value:.1f}", 11, COLORS["muted"], "end"))

        coords = []
        for point, value in enumerate(values):
            x = left + (right - left) * point / max(len(values) - 1, 1)
            y = plot_bottom - (value - low) / (high - low) * (plot_bottom - plot_top)
            coords.append((x, y))
        color = COLORS["orange"] if sensor == "pir" else COLORS["blue"]
        points = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
        parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3"/>')
        for x, y in coords:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}"/>')

        if index == len(SENSORS) - 1:
            first = pd.Timestamp(df.iloc[0]["event_ts_min"]).strftime("%Y-%m-%d %H:%M UTC")
            last = pd.Timestamp(df.iloc[-1]["event_ts_min"]).strftime("%H:%M UTC")
            parts.append(text(left, plot_bottom + 22, first, 11, COLORS["muted"]))
            parts.append(text(right, plot_bottom + 22, last, 11, COLORS["muted"], "end"))

    write_svg("sensor_trends.svg", "".join(parts))


def movement_balance_svg(df: pd.DataFrame) -> None:
    movement = (df["pir"] > 0).astype(int)
    counts = movement.value_counts().reindex([0, 1], fill_value=0)
    total = len(df)
    parts = [
        text(70, 55, "PIR movement labels", 25),
        text(70, 82, f"Sensor-defined classes · {total} joined records", 14, COLORS["muted"]),
    ]
    left, max_width, row_y, row_gap = 260, 690, 230, 190
    categories = [(0, "No movement", COLORS["blue"]), (1, "Movement", COLORS["orange"])]
    max_count = max(int(counts.max()), 1)
    for index, (label, name, color) in enumerate(categories):
        y = row_y + index * row_gap
        count = int(counts[label])
        width = max_width * count / max_count
        pct = 100 * count / total if total else 0
        parts.append(text(70, y + 30, name, 18))
        parts.append(f'<rect x="{left}" y="{y}" width="{max_width}" height="54" rx="8" fill="#edf2f5"/>')
        parts.append(f'<rect x="{left}" y="{y}" width="{width:.1f}" height="54" rx="8" fill="{color}"/>')
        parts.append(text(left + width + 14, y + 24, f"{count} records", 17))
        parts.append(text(left + width + 14, y + 47, f"{pct:.1f}%", 13, COLORS["muted"]))
    parts.append(text(70, 690, "Label rule used by the project: PIR > 0 means movement.", 15, COLORS["muted"]))
    parts.append(text(70, 720, "These are sensor labels, not model predictions.", 15, COLORS["muted"]))
    write_svg("pir_label_balance.svg", "".join(parts))


def correlation_svg(df: pd.DataFrame, corr: pd.DataFrame) -> None:
    columns = SENSORS
    parts = [
        text(72, 55, "Sensor and PIR correlations", 25),
        text(72, 82, f"Pearson correlation · n = {len(df)} · exploratory only", 14, COLORS["muted"]),
    ]
    x0, y0, cell = 235, 160, 112
    for j, column in enumerate(columns):
        parts.append(text(x0 + j * cell + cell / 2, y0 - 14, column, 14, anchor="middle"))
        parts.append(text(x0 - 16, y0 + j * cell + cell / 2 + 5, column, 14, anchor="end"))
        for i, row in enumerate(columns):
            value = float(corr.loc[row, column])
            if value < 0:
                blend = 1 + value
                rgb = (int(193 + (255 - 193) * blend), int(91 + (255 - 91) * blend), int(86 + (255 - 86) * blend))
            else:
                blend = 1 - value
                rgb = (int(49 + (255 - 49) * blend), int(118 + (255 - 118) * blend), int(160 + (255 - 160) * blend))
            fill = "#%02x%02x%02x" % rgb
            x, y = x0 + i * cell, y0 + j * cell
            parts.append(f'<rect x="{x}" y="{y}" width="{cell - 4}" height="{cell - 4}" rx="5" fill="{fill}"/>')
            parts.append(text(x + (cell - 4) / 2, y + cell / 2 + 5, f"{value:.2f}", 16, "#18324b", "middle"))
    parts.append(text(72, 790, "Correlations are descriptive and do not establish causation.", 14, COLORS["muted"]))
    write_svg("sensor_correlation.svg", "".join(parts))


def latest_model_evaluation() -> dict[str, object]:
    metrics_path = OUTPUT / "model_evaluation.csv"
    if not metrics_path.exists():
        return {
            "status": "not_run_in_this_workspace",
            "accuracy": None,
            "weighted_precision": None,
            "weighted_recall": None,
            "reason": "The PySpark model has not been run in this workspace.",
            "metrics_file_after_training": "model_evaluation.csv",
        }

    metrics = pd.read_csv(metrics_path)
    if metrics.empty:
        return {"status": "no_metrics_recorded", "metrics_file": "model_evaluation.csv"}

    latest = metrics.iloc[-1]
    result = {
        "status": "available",
        "evaluated_at_utc": str(latest["evaluated_at_utc"]),
        "train_records": int(latest["train_records"]),
        "test_records": int(latest["test_records"]),
        "accuracy": float(latest["accuracy"]),
        "weighted_precision": float(latest["weighted_precision"]),
        "weighted_recall": float(latest["weighted_recall"]),
        "metrics_file": "model_evaluation.csv",
    }
    for key in (
        "split_type",
        "cutoff_timestamp",
        "test_movement_records",
        "movement_precision",
        "movement_recall",
        "movement_f1",
        "majority_baseline_accuracy",
    ):
        if key in latest.index and not pd.isna(latest[key]):
            if key == "split_type":
                result[key] = str(latest[key])
            elif key == "cutoff_timestamp":
                result[key] = pd.Timestamp(int(latest[key]), unit="s", tz="UTC").isoformat()
            else:
                result[key] = float(latest[key])
    return result


def main() -> None:
    VISUALS.mkdir(parents=True, exist_ok=True)
    df, audit = load_joined_data()
    df.to_csv(OUTPUT / "joined_sensor_data.csv", index=False, date_format="%Y-%m-%dT%H:%M:%SZ")

    stats = df[SENSORS].describe().T
    stats["missing"] = df[SENSORS].isna().sum()
    summary_stats = {
        sensor: {
            metric: (None if pd.isna(value) else float(value))
            for metric, value in row.items()
        }
        for sensor, row in stats.iterrows()
    }
    pir_binary = (df["pir"] > 0).astype(int)
    pir_counts = pir_binary.value_counts().reindex([0, 1], fill_value=0)
    label_counts = {
        name: {
            "records": int(count),
            "share": float(count / len(df)),
        }
        for label, name, count in [
            (0, "no_movement", pir_counts.loc[0]),
            (1, "movement", pir_counts.loc[1]),
        ]
    }
    correlation = df[SENSORS].corr(method="pearson")

    sensor_trends_svg(df)
    movement_balance_svg(df)
    correlation_svg(df, correlation)

    summary = {
        "source": "data/KETI",
        "rooms": sorted(df["room"].unique().tolist()),
        "joined_records": int(len(df)),
        "timestamp_start_utc": df["event_ts_min"].min().isoformat(),
        "timestamp_end_utc": df["event_ts_min"].max().isoformat(),
        "pir_label_counts": label_counts,
        "missing_values_by_sensor": {key: int(value) for key, value in df[SENSORS].isna().sum().items()},
        "source_join_audit": audit,
        "sensor_summary_statistics": summary_stats,
        "pearson_correlation": correlation.to_dict(),
        "model_evaluation": latest_model_evaluation(),
        "notes": [
            "Rows are combined by timestamp using inner joins, matching stream_reader.py.",
            "Movement is labeled by PIR > 0, matching model_training.py.",
            "The model metrics include a chronological holdout when produced by the current model_training.py.",
            "Model metrics are generated by model_training.py, not by this EDA script.",
        ],
    }
    (OUTPUT / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote EDA outputs for {len(df)} joined rows to {OUTPUT}")


if __name__ == "__main__":
    main()
