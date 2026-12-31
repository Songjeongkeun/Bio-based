import pandas as pd
import pyarrow.parquet as pq

P = r"D:\KDT\기반바이오\rxrx3_1ch\data_raw\OpenPhenom_rxrx3_core_embeddings.parquet"
pf = pq.ParquetFile(P)
print(f"rows: {pf.metadata.num_rows:,} | cols: {pf.metadata.num_columns}")
print("first cols:", pf.schema_arrow.names[:4], "... last:", pf.schema_arrow.names[-2:])

df = pd.read_parquet(P, columns=["well_id", "feature_0", "feature_1"])
print(f"unique well_id: {df.well_id.nunique():,}")
print(f"rows per well_id: {df.well_id.value_counts().value_counts().to_dict()}")
print(df.head(3).to_string())
print(f"feature_0 stats: mean {df.feature_0.mean():+.4f} std {df.feature_0.std():.4f}")

PILOT = r"D:\KDT\기반바이오\rxrx3_1ch\out\PILOT_ch1.parquet"
p = pd.read_parquet(PILOT, columns=["well_id", "site", "feature_0", "feature_1"])
print(f"\nPILOT ch1: {len(p):,} rows | unique wells {p.well_id.nunique():,} | sites {p.site.unique()}")
print(p.head(3).to_string())
print(f"feature_0 stats: mean {p.feature_0.mean():+.4f} std {p.feature_0.std():.4f}")
print(f"\nwell_id overlap (pilot vs official): "
      f"{len(set(p.well_id) & set(df.well_id)):,} / {p.well_id.nunique():,}")
