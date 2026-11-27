# Part 1: Load and explore the data
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv("sensor_metrics_iot.csv")

print("File dimensions:", df.shape)
print("Column types:\n", df.dtypes)
print("Data description:\n", df.describe())
print("Missing values in each column:\n", df.isnull().sum())

# Convert timestamps and create time columns
df["Timestamp"] = pd.to_datetime(df["Timestamp"])
df["Hour"] = df["Timestamp"].dt.hour
df["Day"] = df["Timestamp"].dt.day
df["Month"] = df["Timestamp"].dt.month
df["Day_of_week"] = df["Timestamp"].dt.dayofweek

# Store NumPy arrays for the sensor measurements
temperature_array = np.array(df["Temperature_C"].values)
pressure_array = np.array(df["Pressure_Bar"].values)
vibration_array = np.array(df["Vibration_Hz"].values)
machine_health_array = np.array(df["Machine_Health_Index"].values)

# Part 2: Clean the data with NumPy
df["Vibration_Hz"] = df["Vibration_Hz"].fillna(np.nanmedian(df["Vibration_Hz"]))
if df["Vibration_Hz"].isnull().sum() == 0:
    print("There are no missing vibration values.")

# Repair temperature anomalies
original_temperature = df["Temperature_C"].copy()
df["Temperature_C"] = np.where(df["Temperature_C"] > 100, np.nan, df["Temperature_C"])
df["Temperature_C"] = df["Temperature_C"].fillna(np.nanmean(df["Temperature_C"]))

# Repair pressure sensor errors
df["Pressure_Bar"] = np.where(df["Pressure_Bar"] == 0.0, np.nan, df["Pressure_Bar"])
df["Pressure_Bar"] = df["Pressure_Bar"].interpolate()
print("Pressure values after interpolation:\n", df["Pressure_Bar"])

# Create machine status
df["Machine_Status"] = original_temperature.apply(
    lambda value: "Critical" if value > 80 else "Warning" if value > 60 else "Normal"
)

# Part 3: Statistical analysis with NumPy
machine_temperature = df.groupby("Machine_ID")["Temperature_C"].agg(
    Average="mean",
    Standard_deviation="std",
    Minimum="min",
    Maximum="max",
)

print("Turbine statistics:\n", machine_temperature[machine_temperature.index == "TURBINE-01"])
print("Compressor statistics:\n", machine_temperature[machine_temperature.index == "COMPRESSOR-02"])
print("Pump statistics:\n", machine_temperature[machine_temperature.index == "PUMP-03"])

# Correlation analysis
correlation = np.corrcoef([
    df["Temperature_C"],
    df["Pressure_Bar"],
    df["Vibration_Hz"],
    df["Machine_Health_Index"],
])
print(correlation)

row, column = np.unravel_index(np.argmax(np.abs(correlation)), correlation.shape)
correlation_columns = [
    "Temperature_C",
    "Pressure_Bar",
    "Vibration_Hz",
    "Machine_Health_Index",
]
print(
    f"The most correlated pair is: "
    f"({correlation_columns[row]}, {correlation_columns[column]})"
)

# Percentile analysis
for percentile in (25, 50, 75, 95):
    print(
        f"At the {percentile}th percentile: ",
        np.percentile(df["Temperature_C"], percentile),
    )

# Normalize sensor columns
for column_name in ("Temperature_C", "Pressure_Bar", "Vibration_Hz"):
    minimum = np.min(df[column_name])
    maximum = np.max(df[column_name])
    df[column_name] = (df[column_name] - minimum) / (maximum - minimum)

# Part 4: Temporal analysis
hourly_temperature = df.groupby("Hour")["Temperature_C"].mean()

plt.plot(hourly_temperature.index, hourly_temperature.values, color="black", linewidth=2)
plt.title("Temperature by Hour of the Day", fontsize=16, fontweight="bold")
plt.xlabel("Hour", fontsize=12)
plt.ylabel("Temperature", fontsize=12)
plt.grid(True, linestyle="--", alpha=0.7)
plt.tight_layout()
plt.show(block=False)
plt.pause(20)
plt.close()

# Determine the most problematic machine
critical_machines = df[df["Machine_Status"] == "Critical"]["Machine_ID"]
print("The most problematic machine is:", critical_machines.value_counts().idxmax())

# Plot average health index by day
daily_health_index = df.groupby("Day")["Machine_Health_Index"].mean()
plt.plot(daily_health_index.index, daily_health_index.values, color="red", linewidth=2)
plt.title("Average Machine Health Index by Day", fontsize=16, fontweight="bold")
plt.xlabel("Day", fontsize=12)
plt.ylabel("Machine Health Index", fontsize=12)
plt.grid(True, linestyle="--", alpha=0.7)
plt.tight_layout()
plt.show(block=False)
plt.pause(20)
plt.close()

# Find the 10 highest-temperature moments
df["Original_Temperature_C"] = original_temperature
risk_records = df.sort_values("Original_Temperature_C", ascending=False)
print(
    "The 10 highest-risk moments:\n",
    risk_records.head(10)[[
        "Timestamp",
        "Machine_ID",
        "Temperature_C",
        "Machine_Status",
    ]],
)

# Part 5: Visualizations
plt.subplot(1, 2, 1)
plt.hist(original_temperature, bins=15, color="red", edgecolor="black")
plt.title("Temperature Before Cleaning", fontsize=16, fontweight="bold")
plt.xlabel("Temperature", fontsize=12)
plt.ylabel("Count", fontsize=12)

plt.subplot(1, 2, 2)
plt.hist(df["Temperature_C"], bins=15, color="pink", edgecolor="black")
plt.title("Temperature After Cleaning", fontsize=16, fontweight="bold")
plt.xlabel("Temperature", fontsize=12)
plt.ylabel("Count", fontsize=12)
plt.tight_layout()
plt.show(block=False)
plt.pause(20)
plt.close()

# Temperature evolution for the first seven days
first_week = df[df["Day"].isin([1, 2, 3, 4, 5, 6, 7])]
colors = ["blue", "red", "pink"]

for index, machine in enumerate(sorted(df["Machine_ID"].unique()), start=1):
    machine_week = first_week[first_week["Machine_ID"] == machine]
    plt.subplot(1, 3, index)
    plt.plot(
        machine_week["Timestamp"],
        machine_week["Temperature_C"],
        color=colors[index - 1],
        linewidth=2,
    )
    plt.title(f"Temperature - {machine}", fontsize=16, fontweight="bold")
    plt.xlabel("Timestamp", fontsize=12)
    plt.ylabel("Temperature", fontsize=12)
plt.tight_layout()
plt.show(block=False)
plt.pause(20)
plt.close()

# Machine status distribution
status_counts = df["Machine_Status"].value_counts()
plt.pie(
    status_counts.values,
    labels=status_counts.index,
    colors=["orange", "pink", "black"],
    autopct="%1.2f%%",
    startangle=90,
    explode=(0.05, 0.05, 0.05),
)
plt.title("Machine Status Distribution", fontweight="bold", fontsize=16)
plt.tight_layout()
plt.show(block=False)
plt.pause(20)
plt.close()

# Average sensor readings by machine and status
average_temperature = df.groupby("Machine_ID")["Temperature_C"].mean()
plt.subplot(2, 2, 1)
plt.bar(average_temperature.index, average_temperature.values, color="plum", edgecolor="white")
plt.title("Average Temperature by Machine", fontsize=16, fontweight="bold")
plt.xlabel("Machine", fontsize=12)
plt.ylabel("Temperature", fontsize=12)

average_pressure = df.groupby("Machine_Status")["Pressure_Bar"].mean()
plt.subplot(2, 2, 2)
plt.bar(average_pressure.index, average_pressure.values, color="black", edgecolor="white")
plt.title("Average Pressure by Machine Status", fontsize=16, fontweight="bold")
plt.xlabel("Machine Status", fontsize=12)
plt.ylabel("Pressure", fontsize=12)

average_vibration = df.groupby("Machine_Status")["Vibration_Hz"].mean()
plt.subplot(2, 2, 3)
plt.bar(average_vibration.index, average_vibration.values, color="red", edgecolor="white")
plt.title("Average Vibration by Machine Status", fontsize=16, fontweight="bold")
plt.xlabel("Machine Status", fontsize=12)
plt.ylabel("Vibration", fontsize=12)
plt.tight_layout()
plt.show(block=False)
plt.pause(20)
plt.close()

# Part 6: Excel and text reports
with pd.ExcelWriter("iot_report.xlsx", engine="xlsxwriter") as writer:
    df.to_excel(writer, sheet_name="Data", index=False)

    temperature_summary = df.groupby("Machine_ID")["Temperature_C"].agg(
        Average_Temperature="mean",
        Temperature_Standard_Deviation="std",
        Minimum_Temperature="min",
        Maximum_Temperature="max",
    )
    pressure_summary = df.groupby("Machine_ID")["Pressure_Bar"].agg(
        Average_Pressure="mean"
    )
    vibration_summary = df.groupby("Machine_ID")["Vibration_Hz"].agg(
        Average_Vibration="mean"
    )
    health_summary = df.groupby("Machine_ID")["Machine_Health_Index"].agg(
        Average_Machine_Health_Index="mean"
    )

    pd.concat(
        [temperature_summary, pressure_summary, vibration_summary, health_summary],
        axis=1,
    ).to_excel(writer, sheet_name="Machine_Summary", index=False)
    df[df["Machine_Status"] == "Critical"].to_excel(
        writer,
        sheet_name="Critical_Machines",
        index=False,
    )
    hourly_temperature.to_excel(writer, sheet_name="Hourly_Temperature")
    risk_records.head(10)[[
        "Timestamp",
        "Machine_ID",
        "Temperature_C",
        "Machine_Status",
    ]].to_excel(writer, sheet_name="Top_10_Risk")

most_problematic_machine = critical_machines.value_counts().idxmax()
maximum_temperature = risk_records["Original_Temperature_C"].values[0]
maximum_temperature_timestamp = risk_records["Timestamp"].values[0]

with open("iot_report.txt", "w", encoding="utf-8") as report:
    report.write(f"Total number of readings: {df.shape[0]}")
    report.write(
        f"\nCoverage period: ({df['Timestamp'].values[0]} --> "
        f"{df['Timestamp'].values[-1]})"
    )
    report.write(
        f"\nMaximum temperature recorded: {maximum_temperature} "
        f"on {maximum_temperature_timestamp}"
    )
    report.write(f"\nMost problematic machine: {most_problematic_machine}")
    report.write("\nRECOMMENDATIONS:")
    report.write(
        f"\n1. Monitor {most_problematic_machine}, "
        "the most problematic machine."
    )
    report.write("\n2. Replace faulty pressure sensors.")
    report.write("\n3. Set up an automatic alert when T > 80.")
