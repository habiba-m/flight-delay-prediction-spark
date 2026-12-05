# flight-delay-prediction-spark

## Data
uv run python scripts/download_bts.py --years 2018 --months 11
uv run python scripts/download_weather.py --start 2018-10-31 --end 2018-12-02 --stations $(cat data_config/top30_airports.txt)