"""Benchmark queries over the NYC taxi warehouse (trips + zones)."""

QUERIES = {
    "Q1_count": "select count(*) from trips",
    "Q2_payment_agg": """
        select payment_type, count(*), avg(fare_amount), sum(tip_amount)
        from trips group by payment_type order by payment_type""",
    "Q3_week_range": """
        select count(*), avg(trip_distance), max(total_amount) from trips
        where tpep_pickup_datetime >= timestamp '2024-02-10'
          and tpep_pickup_datetime < timestamp '2024-02-17'""",
    "Q4_borough_join": """
        select z.borough, count(*), avg(t.total_amount)
        from trips t join zones z on t.pulocationid = z.locationid
        group by z.borough order by 2 desc, 1""",
    "Q5_top_long_trip_zones": """
        select z.zone, count(*) as n from trips t join zones z on t.pulocationid = z.locationid
        where t.trip_distance > 10 group by z.zone order by n desc, z.zone limit 10""",
    "Q6_hourly": """
        select hour(tpep_pickup_datetime) as h, count(*), avg(tip_amount)
        from trips group by h order by h""",
    "Q7_tip_buckets": """
        select case when tip_amount = 0 then 'none'
                    when tip_amount < 0.15 * fare_amount then 'low' else 'high' end as bucket,
               count(*)
        from trips where payment_type = 1 group by bucket order by bucket""",
    "Q8_borough_pairs": """
        select pz.borough as pickup, dz.borough as dropoff, count(*) as n
        from trips t join zones pz on t.pulocationid = pz.locationid
                     join zones dz on t.dolocationid = dz.locationid
        group by pz.borough, dz.borough order by n desc, pickup, dropoff limit 10""",
    "Q9_selective": """
        select vendorid, count(*), max(total_amount) from trips
        where fare_amount > 200 and passenger_count >= 4 group by vendorid order by vendorid""",
    "Q10_first_week_daily": """
        select day(tpep_pickup_datetime) as d, count(*), sum(total_amount) from trips
        where tpep_pickup_datetime < timestamp '2024-01-08'
        group by d having count(*) > 50000 order by d""",
    "Q11_comma_join_airport": """
        select z.service_zone, count(*), avg(t.airport_fee) from trips t, zones z
        where t.dolocationid = z.locationid and t.airport_fee > 0
        group by z.service_zone order by 1""",
}

# Queries whose unoptimized plan is a cross join of trips x zones (2.5 billion
# candidate pairs); the engine refuses those, so they are skipped without the optimizer.
NEEDS_OPTIMIZER = {"Q11_comma_join_airport"}
