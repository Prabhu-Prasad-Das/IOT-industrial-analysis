# IoT Industrial Sensor Analysis

Google Drive link:
https://drive.google.com/drive/folders/1EU_UZvlZbaPITzUh67qB-5H1NmBdK8Iw?usp=sharing

## Description
Complete analysis of industrial IoT sensor data from 3 machines
(TURBINE-01, COMPRESSOR-02, PUMP-03) using Python, Numpy, Pandas and Matplotlib.
This project covers anomaly detection, data cleaning, statistical analysis
and time series visualization on 25,000 data points.

## Dataset
- 25,000 sensor readings (every 5 minutes)
- Period : January 2026
- Machines : TURBINE-01, COMPRESSOR-02, PUMP-03
- Variables : Temperature, Pressure, Vibration, Health Index
- Injected anomalies : overheating (150 cases), blocked sensors (80 cases),
  network failures (1.5% missing values)

## Features
- Data loading and exploration (shape, dtypes, missing values)
- Datetime parsing and feature extraction (hour, day, month, weekday)
- Anomaly detection using numpy masks and np.where or apply
- Data cleaning : NaN replacement with np.nanmedian and np.nanmean
- Pressure interpolation for blocked sensors
- Machine status classification (Normal / Warning / Critical)
- Statistical analysis per machine (mean, std, min, max)
- Correlation matrix between all numerical variables
- Percentile analysis (25th, 50th, 75th, 95th)
- Min-max normalization using numpy
- Time series analysis (temperature by hour, health index by day)
- 8 professional visualizations
- Excel export with 5 sheets
- Automated text report with recommendations

## Technologies
- Python 3
- Numpy
- Pandas
- Matplotlib
- XlsxWriter

## Key Findings
- 150 critical temperature anomalies detected and cleaned
- 80 blocked pressure sensor readings replaced by interpolation
- Machine status distribution analyzed (Normal / Warning / Critical)
- Sinusoidal day/night temperature oscillation confirmed
- Most problematic machine identified via anomaly count

## Project Structure
- IoT_analysis.py — main analysis script
- sensor_metrics_iot.csv — raw sensor data
- iot_report.xlsx — Excel report with 5 sheets
- iot_report.txt — automated text report

## Author
Prabhu Prasad Das

GitHub: [Prabhu-Prasad-Das](https://github.com/Prabhu-Prasad-Das)


## Generated Outputs

Running the script prints analysis summaries in the terminal, displays charts,
and creates or overwrites the following files in the project directory:

- `iot_report.xlsx` — workbook with five sheets:
  - `Data` — cleaned and normalized sensor data, derived time fields, and machine status.
  - `Machine_Summary` — sensor statistics grouped by machine.
  - `Critical_Machines` — readings classified as critical.
  - `Hourly_Temperature` — average temperature grouped by hour.
  - `Top_10_Risk` — the ten highest-temperature readings.
- `iot_report.txt` — reading count, coverage period, maximum temperature,
  most problematic machine, and recommendations.

Charts are displayed during execution and are not saved as image files.# IOT-industrial-analysis
