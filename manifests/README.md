# Event-Level Split Manifests and Cryptographic Checksums

This directory provides the strictly leak-free, event-level benchmark partitions and SHA-256 verification manifests used across all five experimental tiers.

## Files

1. **`event_split_manifest.csv`** (`10,346` rows):
   - Harmonized index mapping every geographic patch and dated landslide event across all 11 global inventories to its fixed spatial split (`train`, `val`, `test`) and cohort membership flags:
     - `patch_level == True`: **PATCH_4392** (`4,392` unique `128x128` spatial patches used to enforce strict patch-group isolation across Train/Val/Test).
     - `sar_extension == True`: **SAR_5954** (`5,954` all-weather events: `3,790` Train / `999` Val / `1,165` Test).
     - `five_group_common == True`: **COMMON_1282** (`1,282` clear-sky events with `>= 10%` valid Sentinel-2 pixels on both pre- and post-event dates: `799` Train / `219` Val / `264` Test).
   - Relative paths (`s1asc_relpath`, `s1dsc_relpath`, `s2_relpath`) correspond directly to the harmonized `Sen12Landslides` directory layout (`<data_root>/s1asc/...`, `<data_root>/s1dsc/...`, `<data_root>/s2/...`).
   - All local filesystem paths have been stripped for portability and privacy.

2. **`benchmark_views_summary.csv`**:
   - Per-inventory summary of `PATCH_4392`, `SAR_5954`, `COMMON_1282`, clear-sky retention rates (%), and foreground landslide pixel fractions (%), matching Table 1 of the manuscript.

3. **`final_artifacts_sha256.txt`**:
   - Cryptographic SHA-256 checksums for all frozen manuscript figures, LaTeX tables, plotting scripts, and qualitative prediction caches produced under the pre-registered one-shot blind test protocol.
   - To verify integrity against a local artifacts directory:
     ```bash
     sha256sum -c manifests/final_artifacts_sha256.txt
     ```
