from pathlib import Path

import fastf1

# 使用和上一个脚本相同的缓存文件夹
project_dir = Path(__file__).resolve().parent
cache_dir = project_dir / "cache"
cache_dir.mkdir(exist_ok=True)
fastf1.Cache.enable_cache(str(cache_dir))

# 选择 2026 澳大利亚站，R 表示正赛
session = fastf1.get_session(2026, "Australia", "R")

# 下载圈速数据和赛会消息；遥测和天气留到后续读取
session.load(
    laps=True,
    telemetry=False,
    weather=False,
    messages=True,
)

# 复制逐圈数据表，方便后续添加新列
laps = session.laps.copy()

# 将圈速转换为以秒为单位的数字
laps["LapTimeSeconds"] = laps["LapTime"].dt.total_seconds()

# 显示数据规模
print("\nEvent:", session.event["EventName"])
print("Session:", session.name)
print("Lap records:", len(laps))
print("Drivers:", laps["Driver"].nunique())

# 显示前 15 条记录
columns = [
    "Driver",
    "LapNumber",
    "LapTimeSeconds",
    "Compound",
    "TyreLife",
    "Stint",
]

print("\nFirst 15 lap records:")
print(laps[columns].head(15).to_string(index=False))
# 检查圈速缺失，以及同一车手、同一圈是否重复
print("\nMissing lap times:", laps["LapTimeSeconds"].isna().sum())

duplicate_count = laps.duplicated(
    ["DriverNumber", "LapNumber"],
    keep=False,
).sum()
print("Rows with duplicate driver/lap keys:", duplicate_count)

# 看看有多少圈通过了 FastF1 的准确性检查
print("\nAccuracy flags:")
print(laps["IsAccurate"].value_counts(dropna=False))

# 核对警告中车号 27 的圈记录数量
driver_27_count = laps["DriverNumber"].eq("27").sum()
print("\nLap records for driver 27:", driver_27_count)

# 专门查看 NOR 第 9–15 圈
nor_check = laps.loc[
    (laps["Driver"] == "NOR")
    & laps["LapNumber"].between(9, 15)
].copy()

# 用 True/False 表示该圈是否有进站、出站记录
nor_check["PitIn"] = nor_check["PitInTime"].notna()
nor_check["PitOut"] = nor_check["PitOutTime"].notna()

check_columns = [
    "LapNumber",
    "LapTimeSeconds",
    "PitIn",
    "PitOut",
    "TrackStatus",
    "IsAccurate",
]

print("\nNOR lap checks:")
print(nor_check[check_columns].to_string(index=False))
# 每个条件都会为每一行产生 True 或 False
# & 表示：这些条件必须同时满足
keep = (
    # 圈速有效，且排除包含发车过程的第一圈
    laps["LapTimeSeconds"].notna()
    & laps["LapTimeSeconds"].gt(0)
    & laps["LapNumber"].gt(1)
    & laps["DriverNumber"].notna()

    # 排除进站圈和出站圈
    & laps["PitInTime"].isna()
    & laps["PitOutTime"].isna()

    # 整圈只记录到赛道畅通状态
    & laps["TrackStatus"].eq("1")

    # 只使用干胎，并要求有效的胎龄和使用段编号
    & laps["Compound"].isin(["SOFT", "MEDIUM", "HARD"])
    & laps["TyreLife"].gt(0)
    & laps["Stint"].gt(0)

    # 通过准确性检查，未被取消圈速，且不是补出的圈记录
    & laps["IsAccurate"].eq(True)
    & laps["Deleted"].eq(False)
    & laps["FastF1Generated"].eq(False)
)

# 创建筛选后的新表，原始 laps 保留
clean_laps = laps.loc[keep.fillna(False)].copy()
clean_laps = clean_laps.sort_values(["DriverNumber", "LapNumber"])

print("\nCleaning summary:")
print("Original records:", len(laps))
print("Kept records:", len(clean_laps))
print("Excluded records:", len(laps) - len(clean_laps))
print("Drivers remaining:", clean_laps["DriverNumber"].nunique())

# 回头检查 NOR 第 9–15 圈中哪些被保留
nor_after = clean_laps.loc[
    (clean_laps["Driver"] == "NOR")
    & clean_laps["LapNumber"].between(9, 15)
]

print("\nNOR laps remaining between 9 and 15:")
print(
    nor_after[
        ["LapNumber", "LapTimeSeconds", "Compound", "TrackStatus"]
    ].to_string(index=False)
)
# 按车手和真实圈号排序
samples = clean_laps.sort_values(
    ["DriverNumber", "LapNumber"]
).copy()

# 将每位车手上一条记录的信息放到当前行
history_columns = [
    "LapNumber",
    "LapTimeSeconds",
    "TyreLife",
    "Compound",
    "Stint",
]

for column in history_columns:
    samples["Prev" + column] = (
        samples.groupby("DriverNumber")[column].shift(1)
    )

# 检查：上一条记录必须真的是上一圈
consecutive = samples["LapNumber"].eq(
    samples["PrevLapNumber"] + 1
)

# 检查：两圈属于同一轮胎使用段
same_stint = samples["Stint"].eq(samples["PrevStint"])

samples = samples.loc[consecutive & same_stint].copy()

# X：预测时使用的信息，全部来自上一圈
feature_columns = [
    "PrevLapTimeSeconds",
    "PrevTyreLife",
    "PrevCompound",
    "PrevLapNumber",
]
X = samples[feature_columns].copy()

# y：需要预测的这一圈实际圈速
y = samples["LapTimeSeconds"].copy()

print("\nFeature summary:")
print("Clean laps:", len(clean_laps))
print("Consecutive lap pairs:", len(samples))
print("X shape:", X.shape)

# 检查 NOR 的配对是否正确
preview = samples.loc[
    (samples["Driver"] == "NOR")
    & samples["LapNumber"].between(9, 15)
]

print("\nNOR prediction samples:")
print(
    preview[
        [
            "PrevLapNumber",
            "LapNumber",
            "PrevLapTimeSeconds",
            "LapTimeSeconds",
        ]
    ].to_string(index=False)
)
# LapStartTime：这一圈开始的时间
# Time：这一圈结束的时间
# 两者都是相对于本场会话的时间
timed_samples = (
    samples.dropna(subset=["LapStartTime", "Time"])
    .sort_values("LapStartTime")
    .copy()
)

# 根据圈开始时间的第 80 百分位确定分界
cutoff = timed_samples["LapStartTime"].quantile(0.8)

# 训练集：在分界前开始，并且已经结束的圈
train_data = timed_samples.loc[
    (timed_samples["LapStartTime"] < cutoff)
    & (timed_samples["Time"] < cutoff)
].copy()

# 验证集：在分界时刻及之后开始的圈
valid_data = timed_samples.loc[
    timed_samples["LapStartTime"] >= cutoff
].copy()

if train_data.empty or valid_data.empty:
    raise ValueError("时间划分后数据为空，请检查时间字段。")

# 基准预测：下一圈圈速 = 上一圈圈速
valid_data["BaselineSeconds"] = valid_data["PrevLapTimeSeconds"]

# 计算每次预测的误差
errors = valid_data["BaselineSeconds"] - valid_data["LapTimeSeconds"]

baseline_mae = errors.abs().mean()
baseline_rmse = (errors.pow(2).mean()) ** 0.5

print("\nTime split:")
print("Cutoff:", cutoff)
print("Training samples:", len(train_data))
print("Validation samples:", len(valid_data))
print(
    "Boundary samples excluded:",
    len(timed_samples) - len(train_data) - len(valid_data),
)

print("\nPrevious-lap baseline:")
print(f"Validation MAE: {baseline_mae:.3f} seconds")
print(f"Validation RMSE: {baseline_rmse:.3f} seconds")

print("\nFirst 10 validation predictions:")
print(
    valid_data[
        ["Driver", "LapNumber", "BaselineSeconds", "LapTimeSeconds"]
    ].head(10).to_string(index=False)
)
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 数值输入：上一圈圈速、胎龄、圈号
numeric_features = [
    "PrevLapTimeSeconds",
    "PrevTyreLife",
    "PrevLapNumber",
]

# 数值做标准化；轮胎名称转换成数值编码
preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", StandardScaler(), numeric_features),
        (
            "compound",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
            ),
            ["PrevCompound"],
        ),
    ]
)

# 把数据预处理和模型连接起来
ridge_model = Pipeline(
    steps=[
        ("preprocess", preprocessor),
        ("regressor", Ridge(alpha=1.0)),
    ]
)

# 只使用训练集学习，包括标准化和轮胎编码
ridge_model.fit(
    train_data[feature_columns],
    train_data["LapTimeSeconds"],
)

# 使用训练好的模型预测验证集
valid_data["RidgeSeconds"] = ridge_model.predict(
    valid_data[feature_columns]
)

# 使用和基准完全相同的方法计算误差
ridge_errors = valid_data["RidgeSeconds"] - valid_data["LapTimeSeconds"]
ridge_mae = ridge_errors.abs().mean()
ridge_rmse = (ridge_errors.pow(2).mean()) ** 0.5

print("\nModel comparison — validation:")
print(f"Baseline: MAE={baseline_mae:.3f} s, RMSE={baseline_rmse:.3f} s")
print(f"Ridge:    MAE={ridge_mae:.3f} s, RMSE={ridge_rmse:.3f} s")

improvement = (baseline_mae - ridge_mae) / baseline_mae * 100
print(f"MAE reduction versus baseline: {improvement:+.1f}%")
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor

# 使用独立的预处理器，避免重新拟合时影响岭回归
forest_model = Pipeline(
    steps=[
        ("preprocess", clone(preprocessor)),
        (
            "regressor",
            RandomForestRegressor(
                n_estimators=300,
                max_depth=6,
                min_samples_leaf=5,
                random_state=42,
                n_jobs=2,
            ),
        ),
    ]
)

# 使用相同的训练数据
forest_model.fit(
    train_data[feature_columns],
    train_data["LapTimeSeconds"],
)

# 在相同的验证数据上预测
valid_data["ForestSeconds"] = forest_model.predict(
    valid_data[feature_columns]
)

forest_errors = (
    valid_data["ForestSeconds"] - valid_data["LapTimeSeconds"]
)
forest_mae = forest_errors.abs().mean()
forest_rmse = (forest_errors.pow(2).mean()) ** 0.5

# 同时计算训练误差，观察训练与验证表现的差距
train_y = train_data["LapTimeSeconds"]

baseline_train_mae = (
    train_data["PrevLapTimeSeconds"] - train_y
).abs().mean()

ridge_train_mae = (
    ridge_model.predict(train_data[feature_columns]) - train_y
).abs().mean()

forest_train_mae = (
    forest_model.predict(train_data[feature_columns]) - train_y
).abs().mean()

print("\nThree-model comparison — all errors in seconds:")
print(f"{'Model':<15} {'Train MAE':>10} {'Valid MAE':>10} {'Valid RMSE':>11}")
print(
    f"{'Baseline':<15} {baseline_train_mae:>10.3f}"
    f" {baseline_mae:>10.3f} {baseline_rmse:>11.3f}"
)
print(
    f"{'Ridge':<15} {ridge_train_mae:>10.3f}"
    f" {ridge_mae:>10.3f} {ridge_rmse:>11.3f}"
)
print(
    f"{'RandomForest':<15} {forest_train_mae:>10.3f}"
    f" {forest_mae:>10.3f} {forest_rmse:>11.3f}"
)
import matplotlib.pyplot as plt

# 复制验证结果，不修改原始数据
error_review = valid_data.copy()

error_review["AbsoluteErrorSeconds"] = (
    error_review["ForestSeconds"] - error_review["LapTimeSeconds"]
).abs()

# 找出随机森林误差最大的五圈
worst_laps = error_review.nlargest(5, "AbsoluteErrorSeconds")

print("\nFive largest Random Forest validation errors:")
print(
    worst_laps[
        [
            "Driver",
            "LapNumber",
            "PrevLapTimeSeconds",
            "LapTimeSeconds",
            "ForestSeconds",
            "AbsoluteErrorSeconds",
        ]
    ].round(3).to_string(index=False)
)

# 散点图：每个点是一名车手的一圈
actual = error_review["LapTimeSeconds"]
predicted = error_review["ForestSeconds"]

# 两个坐标轴使用相同范围，并保留全部样本
lower = min(actual.min(), predicted.min()) - 0.5
upper = max(actual.max(), predicted.max()) + 0.5

fig, ax = plt.subplots(figsize=(7, 7), layout="constrained")

ax.scatter(
    actual,
    predicted,
    s=35,
    alpha=0.65,
    color="#3B6FB6",
    edgecolors="white",
    linewidths=0.4,
    label="Validation laps",
)

# 虚线上的点表示预测值与真实值完全一致
ax.plot(
    [lower, upper],
    [lower, upper],
    color="#555555",
    linestyle="--",
    linewidth=1.2,
    label="Perfect prediction",
)

ax.set_xlim(lower, upper)
ax.set_ylim(lower, upper)
ax.set_aspect("equal", adjustable="box")

ax.set_xlabel("Actual lap time (seconds)")
ax.set_ylabel("Predicted lap time (seconds)")
ax.set_title(
    "2026 Australian GP - Random Forest\n"
    f"Validation: n={len(error_review)} | "
    f"MAE={forest_mae:.3f}s | RMSE={forest_rmse:.3f}s",
    fontsize=12,
    pad=12,
)

ax.set_axisbelow(True)
ax.grid(color="#E5E7EB", linewidth=0.7)
ax.legend(loc="upper left")

# 保存图片；不弹出阻塞脚本运行的绘图窗口
output_dir = project_dir / "outputs"
output_dir.mkdir(exist_ok=True)

chart_path = output_dir / "australia_2026_rf_validation_v2.png"
fig.savefig(chart_path, dpi=180, facecolor="white")
plt.close(fig)

print("\nChart saved to:", chart_path)
# 检查单个样本对整体 MAE 的影响
impact_review = valid_data.copy()

impact_review["BaselineAE"] = (
    impact_review["BaselineSeconds"]
    - impact_review["LapTimeSeconds"]
).abs()

impact_review["ForestAE"] = (
    impact_review["ForestSeconds"]
    - impact_review["LapTimeSeconds"]
).abs()

sai_mask = (
    impact_review["Driver"].eq("SAI")
    & impact_review["LapNumber"].eq(48)
)

if sai_mask.sum() != 1:
    raise ValueError("Expected exactly one SAI lap 48 validation sample.")

print("\nSensitivity check - MAE in seconds:")

# 第二项仅用于检查影响；正式结果仍使用完整验证集
for label, subset in [
    ("Full validation", impact_review),
    ("Without SAI lap 48 (diagnostic only)", impact_review.loc[~sai_mask]),
]:
    print(f"\n{label}: n={len(subset)}")
    print(f"Baseline MAE: {subset['BaselineAE'].mean():.6f}")
    print(f"Forest MAE:   {subset['ForestAE'].mean():.6f}")

# 从未清洗的原始圈表中查看前后记录
sai_context = laps.loc[
    laps["Driver"].eq("SAI")
    & laps["LapNumber"].between(45, 49)
].copy().sort_values("LapNumber")

# 分段时间转换成秒，仅用于赛后诊断
for sector in [1, 2, 3]:
    sai_context[f"S{sector}"] = (
        sai_context[f"Sector{sector}Time"].dt.total_seconds()
    )

sai_context["PitIn"] = sai_context["PitInTime"].notna()
sai_context["PitOut"] = sai_context["PitOutTime"].notna()

print("\nSAI laps 45-49 - raw lap context:")
print(
    sai_context[
        [
            "LapNumber",
            "LapTimeSeconds",
            "S1",
            "S2",
            "S3",
            "TrackStatus",
            "PitIn",
            "PitOut",
            "IsAccurate",
        ]
    ].round(3).to_string(index=False)
)

import pandas as pd

feature_path = (
    project_dir
    / "outputs"
    / "telemetry_features_2026_R01_R_20260910_214922_679903.json"
)

telemetry = pd.read_json(
    feature_path,
    orient="records",
    dtype={"DriverNumber": "string"},
    convert_dates=False,
)

# 确认读取的是当前比赛
round_number = int(session.event["RoundNumber"])
correct_session = (
    telemetry["Season"].eq(2026)
    & telemetry["RoundNumber"].eq(round_number)
    & telemetry["SessionCode"].eq("R")
)

if telemetry.empty or not correct_session.all():
    raise ValueError("Telemetry file does not match this session.")

# 这四项将作为新增的候选输入
telemetry_fields = [
    "ObservedMinSpeedKmh",
    "MeanSpeedKmh",
    "MeanThrottlePct",
    "BrakeTimePct",
]

# 把来源圈号和特征都明确标记为“上一圈”
lookup = telemetry[
    [
        "Season",
        "RoundNumber",
        "SessionCode",
        "DriverNumber",
        "LapNumber",
        "Status",
        "UsableTimePct",
    ] + telemetry_fields
].rename(
    columns={
        "LapNumber": "PrevLapNumber",
        "Status": "PrevTelemetryStatus",
        "UsableTimePct": "PrevUsableTimePct",
        **{name: "Prev" + name for name in telemetry_fields},
    }
)

lookup["PrevLapNumber"] = lookup["PrevLapNumber"].astype("int64")

join_keys = [
    "Season",
    "RoundNumber",
    "SessionCode",
    "DriverNumber",
    "PrevLapNumber",
]

if (
    lookup[join_keys].isna().any().any()
    or lookup.duplicated(join_keys).any()
):
    raise ValueError("Missing or duplicate telemetry matching keys.")


def attach_previous_telemetry(frame):
    left = pd.DataFrame(frame).copy()

    left["Season"] = 2026
    left["RoundNumber"] = round_number
    left["SessionCode"] = "R"
    left["DriverNumber"] = left["DriverNumber"].astype("string")
    left["PrevLapNumber"] = left["PrevLapNumber"].astype("int64")

    if not left["LapNumber"].eq(left["PrevLapNumber"] + 1).all():
        raise ValueError("Found non-consecutive lap pairs.")

    enriched = left.merge(
        lookup,
        on=join_keys,
        how="left",
        sort=False,
        validate="one_to_one",
        indicator="TelemetryMatch",
    )

    # 核对合并没有改变原有记录、顺序和目标圈速
    pd.testing.assert_frame_equal(
        enriched[left.columns].reset_index(drop=True),
        left.reset_index(drop=True),
    )

    return enriched


train_enriched = attach_previous_telemetry(train_data)
valid_enriched = attach_previous_telemetry(valid_data)

prev_telemetry_fields = ["Prev" + name for name in telemetry_fields]
extended_feature_columns = feature_columns + prev_telemetry_fields

print("\nPrevious-lap telemetry join:")
print("Candidate input columns:", len(extended_feature_columns))

for label, frame in [
    ("Training", train_enriched),
    ("Validation", valid_enriched),
]:
    print(f"\n{label}: {len(frame)} samples")
    print("Matched:", int(frame["TelemetryMatch"].eq("both").sum()))
    print(
        "Previous extraction failed:",
        int(frame["PrevTelemetryStatus"].eq("failed").sum()),
    )
    print(
        "Rows missing telemetry features:",
        int(frame[prev_telemetry_fields].isna().any(axis=1).sum()),
    )
    print(
        "Previous coverage below 95% (diagnostic only):",
        int(frame["PrevUsableTimePct"].lt(95).sum()),
    )

# 用已经检查过的 SAI 47→48 圈验证匹配方向
print("\nSAI target lap 48 - previous telemetry check:")
print(
    valid_enriched.loc[
        valid_enriched["Driver"].eq("SAI")
        & valid_enriched["LapNumber"].eq(48),
        [
            "Driver",
            "PrevLapNumber",
            "LapNumber",
            "PrevObservedMinSpeedKmh",
            "PrevMeanSpeedKmh",
            "PrevUsableTimePct",
        ],
    ].round(3).to_string(index=False)
)
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

MIN_TELEMETRY_COVERAGE = 95.0


def prepare_telemetry_inputs(frame):
    prepared = frame.copy()

    usable = (
        prepared["PrevTelemetryStatus"].eq("ok")
        & prepared["PrevUsableTimePct"].between(
            MIN_TELEMETRY_COVERAGE, 100
        )
        & np.isfinite(prepared[prev_telemetry_fields]).all(axis=1)
    )

    # 只屏蔽新增的遥测特征，保留圈速、轮胎和目标值
    prepared.loc[~usable, prev_telemetry_fields] = np.nan

    # 1表示遥测被屏蔽；0表示遥测通过本次质量规则
    prepared["PrevTelemetryUnavailable"] = (~usable).astype(int)

    return prepared


train_ready = prepare_telemetry_inputs(train_enriched)
valid_ready = prepare_telemetry_inputs(valid_enriched)

telemetry_feature_columns = (
    extended_feature_columns + ["PrevTelemetryUnavailable"]
)

telemetry_numeric_features = (
    numeric_features
    + prev_telemetry_fields
    + ["PrevTelemetryUnavailable"]
)

print("\nTelemetry model preparation:")
print("Training samples:", len(train_ready))
print("Validation samples:", len(valid_ready))
print("Raw input columns:", len(telemetry_feature_columns))
print(
    "Training rows with masked telemetry:",
    int(train_ready["PrevTelemetryUnavailable"].sum()),
)
print(
    "Validation rows with masked telemetry:",
    int(valid_ready["PrevTelemetryUnavailable"].sum()),
)

# 填补和标准化都放进Pipeline，保证只在训练时学习参数
telemetry_numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

telemetry_preprocessor = ColumnTransformer([
    (
        "numeric",
        telemetry_numeric_pipeline,
        telemetry_numeric_features,
    ),
    (
        "compound",
        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        ["PrevCompound"],
    ),
])

# 复制旧随机森林的参数，创建一个尚未训练的新模型
telemetry_model = Pipeline([
    ("preprocess", telemetry_preprocessor),
    ("regressor", clone(forest_model.named_steps["regressor"])),
])

telemetry_model.fit(
    train_ready[telemetry_feature_columns],
    train_ready["LapTimeSeconds"],
)

telemetry_train_predictions = telemetry_model.predict(
    train_ready[telemetry_feature_columns]
)

valid_ready["TelemetryForestSeconds"] = telemetry_model.predict(
    valid_ready[telemetry_feature_columns]
)

telemetry_train_mae = mean_absolute_error(
    train_ready["LapTimeSeconds"],
    telemetry_train_predictions,
)

telemetry_mae = mean_absolute_error(
    valid_ready["LapTimeSeconds"],
    valid_ready["TelemetryForestSeconds"],
)

telemetry_rmse = root_mean_squared_error(
    valid_ready["LapTimeSeconds"],
    valid_ready["TelemetryForestSeconds"],
)

comparison = pd.DataFrame(
    [
        ("Baseline", baseline_train_mae, baseline_mae, baseline_rmse),
        ("Ridge", ridge_train_mae, ridge_mae, ridge_rmse),
        ("RF original", forest_train_mae, forest_mae, forest_rmse),
        (
            "RF telemetry + QC",
            telemetry_train_mae,
            telemetry_mae,
            telemetry_rmse,
        ),
    ],
    columns=["Model", "TrainMAE", "ValidMAE", "ValidRMSE"],
)

print("\nFour-model comparison - errors in seconds:")
print(comparison.round(3).to_string(index=False))

mae_reduction = (forest_mae - telemetry_mae) / forest_mae * 100

print(
    "\nMAE reduction versus original RF: "
    f"{mae_reduction:+.1f}%"
)
#GainSeconds = 原模型绝对误差 − 新模型绝对误差
# ===== Paired validation diagnostics =====

paired = valid_ready.copy()

prediction_columns = {
    "BaselineAbsError": "BaselineSeconds",
    "OriginalAbsError": "ForestSeconds",
    "TelemetryAbsError": "TelemetryForestSeconds",
}

for error_column, prediction_column in prediction_columns.items():
    paired[error_column] = (
        paired[prediction_column] - paired["LapTimeSeconds"]
    ).abs()

paired["GainSeconds"] = (
    paired["OriginalAbsError"] - paired["TelemetryAbsError"]
)

# 1. Compare rows with usable versus masked previous-lap telemetry.
quality_summary = (
    paired.groupby("PrevTelemetryUnavailable")
    .agg(
        Samples=("LapNumber", "size"),
        OriginalMAE=("OriginalAbsError", "mean"),
        TelemetryMAE=("TelemetryAbsError", "mean"),
        MeanGainSeconds=("GainSeconds", "mean"),
        TotalGainSeconds=("GainSeconds", "sum"),
    )
    .rename(index={
        0: "Telemetry used",
        1: "Telemetry masked",
    })
)

print("\nPaired comparison by telemetry quality:")
print(quality_summary.round(6).to_string())

# 2. Sensitivity check only: keep the full validation as the main result.
is_sai_48 = (
    paired["Driver"].eq("SAI")
    & paired["LapNumber"].eq(48)
)

sensitivity_rows = []

for label, subset in [
    ("Full validation", paired),
    ("Without SAI 48 - diagnostic only", paired.loc[~is_sai_48]),
]:
    sensitivity_rows.append({
        "Subset": label,
        "Samples": len(subset),
        "BaselineMAE": subset["BaselineAbsError"].mean(),
        "OriginalMAE": subset["OriginalAbsError"].mean(),
        "TelemetryMAE": subset["TelemetryAbsError"].mean(),
        "MeanGainSeconds": subset["GainSeconds"].mean(),
    })

print("\nSensitivity comparison - MAE in seconds:")
print(
    pd.DataFrame(sensitivity_rows)
    .round(6)
    .to_string(index=False)
)

# 3. Locate the biggest improvements and deteriorations.
review_columns = [
    "Driver",
    "LapNumber",
    "PrevTelemetryUnavailable",
    "OriginalAbsError",
    "TelemetryAbsError",
    "GainSeconds",
]

print("\nThree biggest improvements:")
print(
    paired.nlargest(3, "GainSeconds")[review_columns]
    .round(6)
    .to_string(index=False)
)

print("\nThree biggest deteriorations:")
print(
    paired.nsmallest(3, "GainSeconds")[review_columns]
    .round(6)
    .to_string(index=False)
)
# ===== Save an experiment snapshot =====

import json
import platform
import shutil
from datetime import datetime, timezone
from importlib.metadata import version

created_at = datetime.now(timezone.utc)
run_id = created_at.strftime("australia_2026_%Y%m%dT%H%M%S_%fZ")
snapshot_dir = project_dir / "outputs" / "experiments" / run_id
snapshot_dir.mkdir(parents=True, exist_ok=False)

tables_to_save = {
    "model_comparison": comparison,
    "validation_predictions": paired,
    "training_data": train_ready,
    "telemetry_quality": quality_summary.reset_index(),
    "sensitivity": pd.DataFrame(sensitivity_rows),
}

for name, table in tables_to_save.items():
    table.to_json(
        snapshot_dir / f"{name}.json",
        orient="records",
        date_format="iso",
        double_precision=15,
        indent=2,
        force_ascii=False,
    )

metadata = {
    "run_id": run_id,
    "created_at_utc": created_at.isoformat(),
    "season": 2026,
    "event": str(session.event["EventName"]),
    "session": "R",
    "evaluation_role": "development_validation_not_final_test",
    "primary_metric": "MAE_seconds",
    "current_reference_model": "RF original",
    "training_samples": len(train_ready),
    "validation_samples": len(paired),
    "cutoff_session_seconds": float(cutoff.total_seconds()),
    "original_features": feature_columns,
    "telemetry_features": telemetry_feature_columns,
    "minimum_telemetry_coverage_pct": MIN_TELEMETRY_COVERAGE,
    "rf_parameters": forest_model.named_steps["regressor"].get_params(),
    "python_version": platform.python_version(),
    "package_versions": {
        name: version(name)
        for name in ["fastf1", "pandas", "numpy", "scikit-learn"]
    },
    "telemetry_source_file": feature_path.name,
    "limitations": [
        "Single-race validation inspected repeatedly during development.",
        "Eligibility of both laps is determined retrospectively.",
        "Excluding SAI lap 48 is diagnostic only.",
        "Cross-race generalisation has not been established.",
    ],
}

(snapshot_dir / "metadata.json").write_text(
    json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False),
    encoding="utf-8",
)

shutil.copy2(
    project_dir / "02_load_race.py",
    snapshot_dir / "02_load_race.py",
)
shutil.copy2(feature_path, snapshot_dir / feature_path.name)

print("\nExperiment snapshot saved to:", snapshot_dir)
print("Validation rows saved:", len(paired))
print("Snapshot files:", len(list(snapshot_dir.iterdir())))
# ===== Check the reusable cleaning function =====

from lap_pipeline import clean_race_laps

raw_before = session.laps.copy(deep=True)
clean_from_function = clean_race_laps(session.laps)

# The new function must reproduce the original result exactly.
pd.testing.assert_frame_equal(
    clean_laps,
    clean_from_function,
    check_exact=True,
)

# The function must not modify its input.
pd.testing.assert_frame_equal(
    raw_before,
    session.laps,
    check_exact=True,
)

# Include the new helper file in this run's snapshot.
shutil.copy2(
    project_dir / "lap_pipeline.py",
    snapshot_dir / "lap_pipeline.py",
)

print("\nCleaning function checks:")
print("PASS: result matches the original cleaning code")
print("PASS: original input unchanged")
print("Clean laps:", len(clean_from_function))
print("Drivers:", clean_from_function["Driver"].nunique())
print("Snapshot files after adding helper:", len(list(snapshot_dir.iterdir())))
# ===== Check pairing and time-split functions =====

from lap_pipeline import make_next_lap_samples, split_by_session_time

clean_before_pairing = clean_from_function.copy(deep=True)
samples_new = make_next_lap_samples(clean_from_function)

pd.testing.assert_frame_equal(
    samples, samples_new, check_exact=True
)
pd.testing.assert_frame_equal(
    clean_before_pairing, clean_from_function, check_exact=True
)

samples_before_split = samples_new.copy(deep=True)

train_new, valid_new, cutoff_new, split_info = (
    split_by_session_time(samples_new)
)

# The old validation table also contains model predictions.
# Compare only the columns present before model training.
base_columns = samples.columns

pd.testing.assert_frame_equal(
    train_data.loc[:, base_columns],
    train_new,
    check_exact=True,
)
pd.testing.assert_frame_equal(
    valid_data.loc[:, base_columns],
    valid_new,
    check_exact=True,
)
pd.testing.assert_frame_equal(
    samples_before_split, samples_new, check_exact=True
)

assert cutoff_new == cutoff, "The cutoff changed."

old_boundary_count = (
    len(timed_samples) - len(train_data) - len(valid_data)
)
assert split_info["boundary_rows"] == old_boundary_count

print("\nPairing and time-split checks:")
print("PASS: paired samples match")
print("PASS: training and validation tables match")
print("PASS: cutoff and boundary count match")
print("PASS: function inputs unchanged")
print("Consecutive lap pairs:", len(samples_new))
print("Training samples:", len(train_new))
print("Validation samples:", len(valid_new))
print("Boundary samples excluded:", split_info["boundary_rows"])
print("Missing-time samples excluded:", split_info["missing_time_rows"])