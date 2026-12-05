# flight-delay-prediction-spark

## Data
```bash
uv run python scripts/download_bts.py --years 2018 --months 11
curl -L -o data/external/ourairports_airports.csv https://davidmegginson.github.io/ourairports-data/airports.csv
uv run python scripts/build_station_map.py
uv run python scripts/download_weather.py --start 2018-10-31 --end 2018-12-02
```

Station IDs: BTS uses IATA codes; IEM uses FAA IDs in the lower 48 and ICAO IDs elsewhere.
`scripts/build_station_map.py` builds the mapping from OurAirports (downloaded YYYY-MM-DD).
Because OurAirports reflects current codes, not 2018's, PBI (since recoded to DJT) is set by
hand in the script. PSE has no IEM data for Nov 2018 and is left to the fill step.
Weather files have an `airport` column (BTS code) added before IEM's `station` column; join on `airport`.