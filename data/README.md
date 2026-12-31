# Input data

The two input files are public, but they are not redistributed in this repository.
Download them from the Public Data Portal of the Republic of Korea and save them here
under the names below. `python scripts/check_artifact.py --data-only` then compares them
with the checksums of the files used in the article.

| File | Content | Source | SHA-256 of the file used |
|---|---|---|---|
| `hamdeok_sales.xlsx` | Daily hydrogen sold (kg) and daily fill counts by vehicle class at the Hamdeok green hydrogen refueling station, Jeju, 1 Nov 2024 to 15 Jul 2025 (256 rows; 15 Feb 2025 is missing) | Korea Gas Technology Corporation, hydrogen refueling station daily sales volume, dataset 15150250, https://www.data.go.kr/data/15150250/fileData.do | `8f90660ac0a2ce8f81b97232ab34ab09c11a3ec314bb5afaf148ad197a350951` |
| `kpx_wind.csv` | Hourly Jeju wind generation, 1 Jan 2020 to 31 Dec 2023 (1,461 rows, one per day) | Korea Power Exchange, hourly solar and wind generation in the Jeju region, dataset 15127502, https://www.data.go.kr/data/15127502/fileData.do | `85afea8714d9138d199961376eb8db4ae903fb70563067e8805b61dfda1be8c1` |

Check the reuse terms of the portal before redistributing the files.

## Expected format

`hamdeok_sales.xlsx` is read by `load_hamdeok()` in `src/data.py`. The portal file covers
several stations; keep the Hamdeok rows and use these column names:

    Serial No. | Hydrogen Refueling Station | Location | Sale Date | H2 Sold (kg) |
    Commercial Vehicles (>6 kg) | Passenger Vehicles (<=6 kg)

Only `Sale Date`, `H2 Sold (kg)` and the two count columns are used.

`kpx_wind.csv` is read by `load_kpx()` in `src/data.py`, one row per day:

    Year, Month, Day, H00, H01, ..., H23

where `Hhh` is the generation in the hour starting at hh:00. The series is normalized by its
99.9th percentile, so the unit (kWh or MWh) does not affect the results.

A file downloaded later can differ from the one used in the article (a portal revision or a
different export), and its checksum will then not match. The simulations still run with
`python reproduce.py --rerun`, but the numbers need not equal the published ones.

## Preprocessing (`src/data.py`, `src/experiment.py`)

* Station records: the missing day is filled by linear interpolation of sales and fill counts
  and counts are rounded. Fill sizes are reconstructed per day by class-truncated gamma draws and
  one bisection-scaled daily factor, so that daily sales, both fill counts and the class bounds
  (passenger [0.5, 6] kg, commercial (6, 40] kg) hold together. The seed is
  1000 x year + realization. Arrival hours follow an assumed hour-of-day intensity, so hourly
  demand is a reconstruction, not a measurement.
* Wind: resource year y is the window 1 Nov y to 15 Jul y+1 (257 days), paired day by day with the
  station calendar, for y = 2020, 2021, 2022. The contracted wind capacity scales the per-unit series.
* Tariff and emission factor are parameters in `src/system.py`: KEPCO industrial (Gap) II
  high-voltage A, option II schedule of 16 May 2023 plus 14 KRW/kWh, and 0.4567 kgCO2/kWh.
