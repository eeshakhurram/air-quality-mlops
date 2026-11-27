# Dataset card: Beijing Multi-Site Air Quality

| Item | Value |
|---|---|
| Name | Beijing Multi-Site Air Quality (UCI Machine Learning Repository, id 501) |
| Source page | https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data |
| Direct download | https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip |
| Citation | Chen, S. (2017). Beijing Multi-Site Air Quality [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5RK5G |
| Licence | Creative Commons Attribution 4.0 (CC BY 4.0): use, share and adapt with attribution |
| Original providers | Beijing Municipal Environmental Monitoring Center (pollution), China Meteorological Administration (weather) |
| Coverage | 12 monitoring stations in Beijing, hourly, 2013-03-01 to 2017-02-28 (420,768 rows) |
| Personal / sensitive data | None. Environmental sensor measurements only, no information about people |

## Columns after ingestion (snake_case names used in this project)

| Column | Original | Meaning | Unit |
|---|---|---|---|
| datetime | year, month, day, hour | timestamp of the hourly measurement | local time |
| station | station | monitoring site name (entity key) | - |
| pm25 | PM2.5 | fine particulate matter (TARGET source) | ug/m3 |
| pm10 | PM10 | coarse particulate matter | ug/m3 |
| so2, no2, co, o3 | SO2, NO2, CO, O3 | gaseous pollutants | ug/m3 |
| temp | TEMP | temperature | deg C |
| pres | PRES | air pressure | hPa |
| dewp | DEWP | dew point temperature | deg C |
| rain | RAIN | precipitation | mm |
| wd | wd | wind direction (16 compass points) | - |
| wspm | WSPM | wind speed | m/s |

## Why this dataset fits the project
* Hourly PM2.5 with matching weather variables, so it fits time-series forecasting directly.
* 4 years cover several seasonal cycles; 12 stations allow per-station and cross-station analysis.
* Real missing values (about 1-5% per pollutant) need proper handling in validation and preprocessing.
* Beijing's pollution fell over this period after clean-air policies were introduced, which gives a
  realistic source of data drift for the monitoring/retraining part of the project.

## ML task definition
* Target: PM2.5 at a station **6 hours ahead** (`target_pm25_t_plus_6h`).
* Alert: raised when the forecast is >= **75 ug/m3** (China 24-hour Grade II limit).
* Split: chronological 70% train / 15% validation / 15% test, with a 6-hour gap between splits.

## Limitations, bias and possible harm
* Only Beijing, 2013-2017: the model will NOT generalise to other cities (e.g. Lahore, Karachi) or to
  current years without retraining on local data.
* Station sensors can fail or drift; long gaps (> 6 h) are not filled and those rows are dropped.
* Missed alerts (false negatives) could expose sensitive groups to unhealthy air, so alert recall is
  part of the quality gate. False alarms reduce trust, so precision is also reported.
* The forecast is decision support, not an official health warning.
