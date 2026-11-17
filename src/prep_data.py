"""Turn the raw Open Bandit CSVs (11 GB) into one slim parquet file.

Keeps the columns V1 needs and drops the ~80 user-item affinity columns.
Run from the project folder: python src/prep_data.py
"""
from pathlib import Path
import pyarrow as pa
import pyarrow.csv as pcsv
import pyarrow.parquet as pq

RAW = Path("data/raw/extracted/open_bandit_dataset")
OUT = Path("data/obd_slim.parquet")
KEEP = ["timestamp", "item_id", "position", "click", "propensity_score",
        "user_feature_0", "user_feature_1", "user_feature_2", "user_feature_3"]
TYPES = {"item_id": pa.int16(), "position": pa.int8(), "click": pa.int8(),
         "propensity_score": pa.float32(), "timestamp": pa.string()}

writer = None
for policy in ["random", "bts"]:
    for campaign in ["all", "men", "women"]:
        path = RAW / policy / campaign / f"{campaign}.csv"
        reader = pcsv.open_csv(
            path,
            read_options=pcsv.ReadOptions(block_size=256 << 20),
            convert_options=pcsv.ConvertOptions(include_columns=KEEP, column_types=TYPES),
        )
        n = 0
        for batch in reader:
            t = pa.Table.from_batches([batch])
            t = t.append_column("policy", pa.array([policy] * len(t), pa.dictionary(pa.int8(), pa.string())))
            t = t.append_column("campaign", pa.array([campaign] * len(t), pa.dictionary(pa.int8(), pa.string())))
            for c in ["user_feature_0", "user_feature_1", "user_feature_2", "user_feature_3"]:
                i = t.schema.get_field_index(c)
                t = t.set_column(i, c, t[c].dictionary_encode())
            if writer is None:
                writer = pq.ParquetWriter(OUT, t.schema, compression="zstd")
            writer.write_table(t.cast(writer.schema))
            n += len(t)
        print(f"{policy}/{campaign}: {n:,} rows", flush=True)
writer.close()
print("wrote", OUT)
