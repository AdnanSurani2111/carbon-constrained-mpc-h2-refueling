# Data and parameter sources

* Station records and KPX series: see `data/README.md`.
* Tariff: KEPCO industrial (Gap) II high-voltage A, option II energy charges (industrial (Eul) rates in the sensitivity
  stages `eul*`, `Params(tariff="eul")`), schedule effective 16 May 2023, plus a
  14 KRW/kWh energy-proportional surcharge (`src/system.py: tou_tariff`). Saturday peak hours are billed as mid-load,
  Sundays as light-load.
* Grid emission factor: 0.4567 kgCO2/kWh (CO2 component of the national factor for purchased electricity, 2014-2016 average, published in 2018 by the Greenhouse Gas Inventory and Research Center of Korea; reproduced on p. 42 of the 2020 Korea Appraisal Board report for the Ministry of Land, Infrastructure and Transport, https://www.codil.or.kr/filebank/original/RK/OTKCRK200485/OTKCRK200485.pdf); results depend on
  it only through the grid allowance CI_cap / EF.
* Carbon-intensity limit: 4 kgCO2e/kgH2 upper limit of the Korean clean-hydrogen certification (IEA policy database);
  the model counts electricity only (well-to-gate, electrolysis + compression).
* Electrolyser: 3.3 MW (Haengwon plant), SEC 55.6 kWh/kg, compression 2.5 kWh/kg.
