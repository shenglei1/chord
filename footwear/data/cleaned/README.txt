Cleaned WMS source tables
=========================

Source: Rodrigo Furlan de Assis (2024), Order Picking Dataset from a Warehouse
of a Footwear Manufacturing Company, Version 1, Mendeley Data.
DOI: https://doi.org/10.17632/pf2w725pw3.1
Licence: CC BY 4.0; see ../../../LICENSE-DATA-CC-BY-4.0.txt.
These files are filtered and annotated derivatives of ../raw/.

Files
-----
Customer_Order.csv: 64,625 order lines, totalling 130,690 units.
Picking_Wave.csv: 130,690 unit-picking rows with valid storage coordinates.
excluded_waves.csv: 4,046 excluded waves and their exclusion reasons.
cleaning_report.json: stage counts, checksums and data-consistency checks.

The CSV files use UTF-8 and comma delimiters. Original columns are retained
with surrounding whitespace removed. source_row is the source CSV line number
(the header is line 1). Picking_Wave.csv adds task_id, source coordinates,
rack level and grid coordinates. task_id = source_row - 1. Repeated unit rows
are retained. Unverified size codes are not guessed or corrected.

Filtering
---------
1. Original picking table: 9,707 waves and 215,192 unit rows.
2. Complete storage coordinates: 7,323 waves and 161,347 rows.
3. Manual rack levels 1 or 2: 7,322 waves and 161,323 rows.
4. Matching item demand after harmonising known half-size codes:
   5,661 waves and 130,690 rows.
5. Unique creation date per wave: the retained counts are unchanged.

The 77 waves appearing only in the order table are outside the picking-wave
population. Waves are removed as a whole; missing coordinates are not imputed.

Inputs and split
----------------
The evaluation reads ../processed/tasks.csv and ../processed/waves.csv.
The cleaned picking rows match processed tasks by immutable source_row.
Train (January--June 2023): 3,275 waves / 75,117 tasks.
Validation (July--August): 1,258 waves / 29,118 tasks.
Test (September--October): 1,128 waves / 26,455 tasks.
Each retained wave has 1--30 tasks. No customer order crosses splits.

The dataset supplies demand, wave membership and storage locations.
AGV/picker counts, service delay and single-unit grid travel are simulation
settings, not observed execution traces. All methods use the same wave inputs.

Reproduce from the footwear directory:
python provenance/clean_footwear_data.py
