from pathlib import Path

import fastf1

project_dir = Path(__file__).resolve().parent
cache_dir = project_dir / "cache"
cache_dir.mkdir(exist_ok=True)
fastf1.Cache.enable_cache(str(cache_dir))

session = fastf1.get_session(2026, "Australia", "R")

# 这次开启遥测读取
session.load(
    laps=True,
    telemetry=True,
    weather=False,
    messages=True,
)

# 保存两圈的数据，方便下一步画图
telemetry_by_lap = {}
lap_by_number = {}

for lap_number in [47, 48]:
    matching_laps = session.laps.loc[
        session.laps["Driver"].eq("SAI")
        & session.laps["LapNumber"].eq(lap_number)
    ]

    if len(matching_laps) != 1:
        raise ValueError(f"Expected one record for SAI lap {lap_number}.")

    lap = matching_laps.iloc[0]
    car = lap.get_car_data().copy()

    if len(car) < 2:
        raise ValueError(f"Insufficient telemetry for lap {lap_number}.")

    # 每个采样点距离本圈开始经过了多少秒
    car["LapSeconds"] = (
        car["SessionTime"] - lap["LapStartTime"]
    ).dt.total_seconds()

    if not car["SessionTime"].is_monotonic_increasing:
        raise ValueError("Telemetry timestamps are not in time order.")

    gaps = car["SessionTime"].diff().dt.total_seconds()

    telemetry_by_lap[lap_number] = car
    lap_by_number[lap_number] = lap

    print(f"\nSAI lap {lap_number}")
    print(f"Official lap time: {lap['LapTime'].total_seconds():.3f} s")
    print(f"Telemetry samples: {len(car)}")
    print(
        f"Sample coverage: {car['LapSeconds'].min():.3f}"
        f" to {car['LapSeconds'].max():.3f} s"
    )
    print(f"Largest sampling gap: {gaps.max():.3f} s")

    columns = [
        "LapSeconds",
        "Speed",
        "Throttle",
        "Brake",
        "nGear",
        "RPM",
    ]

    print("\nFirst five samples:")
    print(car[columns].head(5).round(3).to_string(index=False))

    print("\nMissing values:")
    print(car[columns].isna().sum().to_string())
from datetime import datetime

import matplotlib
matplotlib.use("Agg")  # 只保存图片，不打开交互绘图窗口
import matplotlib.pyplot as plt

# 橙色实线：第47圈；蓝色虚线：第48圈
styles = {
    47: {"color": "#D97732", "linestyle": "-"},
    48: {"color": "#3B6FB6", "linestyle": "--"},
}

fig, ax = plt.subplots(figsize=(11, 5.5))

for lap_number in [47, 48]:
    # 每圈单独计算距离，保留其他遥测字段
    car = telemetry_by_lap[lap_number].add_distance()
    lap = lap_by_number[lap_number]
    lap_time = lap["LapTime"].total_seconds()

    # 仅用于绘图：间隔超过1秒时断开连线，不删除采样点
    time_gaps = car["SessionTime"].diff().dt.total_seconds()
    segments = time_gaps.gt(1.0).cumsum()

    for segment_number, block in car.groupby(segments):
        label = (
            f"Lap {lap_number}: {lap_time:.3f}s, n={len(car)}"
            if segment_number == 0
            else "_nolegend_"
        )

        ax.plot(
            block["Distance"],
            block["Speed"],
            color=styles[lap_number]["color"],
            linestyle=styles[lap_number]["linestyle"],
            linewidth=1.5,
            marker=".",
            markersize=2.5,
            label=label,
        )

    print(
        f"Lap {lap_number}: "
        f"estimated distance at last sample = "
        f"{car['Distance'].iloc[-1]:.1f} m; "
        f"gaps > 1s = {int(time_gaps.gt(1.0).sum())}"
    )

ax.set_title("2026 Australian GP - SAI speed comparison", pad=12)
ax.set_xlabel("Estimated distance (m)")
ax.set_ylabel("Speed (km/h)")
ax.set_xlim(left=0)
ax.set_ylim(bottom=0)

ax.set_axisbelow(True)
ax.grid(color="#E5E7EB", linewidth=0.7)
ax.legend(loc="lower left")

fig.text(
    0.5,
    0.025,
    "Public telemetry | Distance estimated from speed; alignment is approximate. "
    "Gaps > 1s are not connected.",
    ha="center",
    fontsize=9,
    color="#555555",
)
fig.tight_layout(rect=(0, 0.07, 1, 1))

output_dir = project_dir / "outputs"
output_dir.mkdir(exist_ok=True)

# 每次使用新文件名，避免覆盖正在查看的图片
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
chart_path = output_dir / f"sai_47_48_speed_{timestamp}.png"

fig.savefig(chart_path, dpi=180, facecolor="white")
plt.close(fig)

print("\nChart saved to:", chart_path)
print("\nTo open the chart, run:")
print(f'Invoke-Item "{chart_path}"')
import numpy as np
import pandas as pd


def summarize_telemetry(car, lap_seconds):
    """把一圈遥测转换成特征和数据质量指标。"""
    if lap_seconds <= 0:
        raise ValueError("Lap duration must be positive.")

    t = car["LapSeconds"]
    speed = car["Speed"]
    throttle = car["Throttle"]
    brake = car["Brake"].map({True: 1.0, False: 0.0})

    # 每个采样点与前一个点之间的时间间隔
    dt = t.diff()

    # 不把无效油门值、缺失值或圈外数据用于计算
    valid_point = (
        t.between(0, lap_seconds)
        & np.isfinite(speed)
        & speed.ge(0)
        & throttle.between(0, 100)
        & brake.notna()
    )

    # 一个有效时间段需要两端数据有效，且间隔不超过1秒
    valid_interval = (
        valid_point
        & valid_point.shift(1, fill_value=False)
        & dt.gt(0)
        & dt.le(1.0)
    )

    weights = dt.loc[valid_interval]
    usable_seconds = weights.sum()

    if usable_seconds <= 0:
        raise ValueError("No usable telemetry intervals.")

    def weighted_mean(values):
        return float(
            (values.loc[valid_interval] * weights).sum()
            / usable_seconds
        )

    # 连续量：用区间两端平均值近似该区间的平均值
    interval_speed = (speed + speed.shift(1)) / 2
    interval_throttle = (throttle + throttle.shift(1)) / 2

    # 刹车开关：近似认为上一采样值保持到下一采样点
    interval_brake = brake.shift(1)

    return {
        "Samples": len(car),
        "UsableSeconds": float(usable_seconds),
        "UsableTimePct": float(100 * usable_seconds / lap_seconds),
        "ObservedMinSpeedKmh": float(speed.loc[valid_point].min()),
        "MeanSpeedKmh": weighted_mean(interval_speed),
        "MeanThrottlePct": weighted_mean(interval_throttle),
        "BrakeTimePct": 100 * weighted_mean(interval_brake),
    }


summary_rows = []

for lap_number in [47, 48]:
    lap_seconds = lap_by_number[lap_number]["LapTime"].total_seconds()

    features = summarize_telemetry(
        telemetry_by_lap[lap_number],
        lap_seconds,
    )

    summary_rows.append({
        "LapNumber": lap_number,
        **features,
    })

telemetry_summary = pd.DataFrame(summary_rows).set_index("LapNumber")

print("\nTelemetry feature summary:")
# 转置显示：每列对应一圈，方便比较
print(telemetry_summary.T.round(3).to_string())
# 沿用刚才两圈摘要中的字段
feature_fields = list(telemetry_summary.columns)
lap_table = session.laps.copy()

# 后续需要按车号和圈号准确匹配，不能缺少这些标识
if lap_table[["DriverNumber", "LapNumber"]].isna().any().any():
    raise ValueError("Missing driver number or lap number.")

batch_rows = []
round_number = int(session.event["RoundNumber"])

print("\nStarting full-race telemetry extraction...")

for processed, (_, lap) in enumerate(lap_table.iterlaps(), start=1):
    row = {
        "Season": 2026,
        "RoundNumber": round_number,
        "SessionCode": "R",
        "DriverNumber": str(lap["DriverNumber"]),
        "Driver": lap["Driver"],
        "LapNumber": int(lap["LapNumber"]),
        "Status": "ok",
        "Error": "",
        **{name: np.nan for name in feature_fields},
    }

    try:
        if pd.isna(lap["LapTime"]) or pd.isna(lap["LapStartTime"]):
            raise ValueError("Missing lap time or start time.")

        lap_seconds = lap["LapTime"].total_seconds()

        if not np.isfinite(lap_seconds) or lap_seconds <= 0:
            raise ValueError("Invalid lap duration.")

        car = lap.get_car_data().copy()

        if len(car) < 2:
            raise ValueError("Fewer than two telemetry samples.")

        if not car["SessionTime"].is_monotonic_increasing:
            raise ValueError("Telemetry timestamps are not in order.")

        car["LapSeconds"] = (
            car["SessionTime"] - lap["LapStartTime"]
        ).dt.total_seconds()

        features = summarize_telemetry(car, lap_seconds)

        if not 0 < features["UsableTimePct"] <= 100.000001:
            raise ValueError("Invalid usable-time percentage.")

        row.update(features)

    except (KeyError, ValueError) as exc:
        # 保留失败的圈和具体原因，特征保持缺失，不填成0
        row["Status"] = "failed"
        row["Error"] = f"{type(exc).__name__}: {exc}"

    batch_rows.append(row)

    if processed % 100 == 0 or processed == len(lap_table):
        print(f"Processed {processed}/{len(lap_table)} laps")

batch_features = pd.DataFrame(batch_rows)

# 检查没有漏行，也没有重复的匹配键
key_columns = [
    "Season",
    "RoundNumber",
    "SessionCode",
    "DriverNumber",
    "LapNumber",
]

if len(batch_features) != len(lap_table):
    raise ValueError("Output row count does not match input.")

if batch_features.duplicated(key_columns).any():
    raise ValueError("Duplicate driver/lap keys in output.")

# 保存成JSON；缺失特征会保存为null，而不是0
batch_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
feature_path = output_dir / (
    f"telemetry_features_2026_R{round_number:02d}_R_"
    f"{batch_timestamp}.json"
)

batch_features.to_json(
    feature_path,
    orient="records",
    indent=2,
    force_ascii=False,
)

successful = batch_features["Status"].eq("ok")

print("\nBatch extraction summary:")
print("Input lap records:", len(lap_table))
print("Output records:", len(batch_features))
print("Successful:", int(successful.sum()))
print("Failed:", int((~successful).sum()))
print("Duplicate keys:", int(batch_features.duplicated(key_columns).sum()))

print("\nUsable-time percentage for successful rows:")
print(
    batch_features.loc[successful, "UsableTimePct"]
    .describe()
    .round(3)
    .to_string()
)

if (~successful).any():
    print("\nFirst five failed records:")
    print(
        batch_features.loc[
            ~successful,
            ["Driver", "LapNumber", "Error"],
        ].head(5).to_string(index=False)
    )

