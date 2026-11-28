"""Download NYC TLC yellow-taxi trips and build the benchmark warehouse.

Source: NYC Taxi & Limousine Commission, TLC Trip Record Data
https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
Published as NYC Open Data, free to use without restriction
(https://opendata.cityofnewyork.us/overview/#termsofuse). Files are
downloaded at runtime and never committed.

Output (data/warehouse/):
  trips.parquet         Jan-Mar 2024 trips, sorted by pickup time, 128Ki-row row groups
  zones.parquet         265 taxi zones (LocationID -> Borough, Zone, service_zone)
  trips_sample.parquet  250,000-row uniform sample (seed 0) for the row-engine benchmark
"""

from __future__ import annotations

import argparse
import os
import urllib.request

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

BASE = "https://d37ci6vzurychx.cloudfront.net"
MONTHS = ["2024-01", "2024-02", "2024-03"]
ROW_GROUP = 131_072


def download(url: str, dest: str) -> None:
    if os.path.exists(dest):
        return
    print(f"downloading {url}")
    tmp = dest + ".part"
    urllib.request.urlretrieve(url, tmp)
    os.replace(tmp, dest)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--sample-rows", type=int, default=250_000)
    args = ap.parse_args()
    raw = os.path.join(args.data_dir, "raw")
    wh = os.path.join(args.data_dir, "warehouse")
    os.makedirs(raw, exist_ok=True)
    os.makedirs(wh, exist_ok=True)

    paths = []
    for m in MONTHS:
        p = os.path.join(raw, f"yellow_tripdata_{m}.parquet")
        download(f"{BASE}/trip-data/yellow_tripdata_{m}.parquet", p)
        paths.append(p)
    zones_csv = os.path.join(raw, "taxi_zone_lookup.csv")
    download(f"{BASE}/misc/taxi_zone_lookup.csv", zones_csv)

    tables = []
    for p in paths:
        t = pq.read_table(p)
        t = t.rename_columns([c.lower() for c in t.column_names])
        tables.append(t)
    trips = pa.concat_tables(tables, promote_options="permissive")
    ts = trips["tpep_pickup_datetime"].cast(pa.timestamp("us"))
    trips = trips.set_column(trips.column_names.index("tpep_pickup_datetime"), "tpep_pickup_datetime", ts)
    trips = trips.set_column(trips.column_names.index("tpep_dropoff_datetime"), "tpep_dropoff_datetime",
                             trips["tpep_dropoff_datetime"].cast(pa.timestamp("us")))
    lo = pa.scalar(np.datetime64("2024-01-01T00:00:00", "us"))
    hi = pa.scalar(np.datetime64("2024-04-01T00:00:00", "us"))
    raw_rows = trips.num_rows
    trips = trips.filter(pc.and_(pc.greater_equal(ts, lo), pc.less(ts, hi)))
    trips = trips.sort_by("tpep_pickup_datetime")
    print(f"trips: {raw_rows:,} raw rows, {trips.num_rows:,} with pickup in Jan-Mar 2024")
    pq.write_table(trips, os.path.join(wh, "trips.parquet"), row_group_size=ROW_GROUP)

    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(trips.num_rows, size=min(args.sample_rows, trips.num_rows), replace=False))
    pq.write_table(trips.take(pa.array(idx)), os.path.join(wh, "trips_sample.parquet"), row_group_size=32_768)

    zones = pacsv.read_csv(zones_csv)
    zones = zones.rename_columns([c.lower() for c in zones.column_names])
    pq.write_table(zones, os.path.join(wh, "zones.parquet"))
    print(f"zones: {zones.num_rows} rows; wrote {wh}")


if __name__ == "__main__":
    main()
