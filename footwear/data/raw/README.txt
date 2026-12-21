WMS source data used in the CHORD--CAHR study
============================================

Source: Order Picking Dataset from a Warehouse of a Footwear Manufacturing Company
Creator: Rodrigo Furlan de Assis
Version: 1 (2024), Mendeley Data
DOI: https://doi.org/10.17632/pf2w725pw3.1
URL: https://data.mendeley.com/datasets/pf2w725pw3/1
Licence: Creative Commons Attribution 4.0 International (CC BY 4.0).
Licence text: ../../../LICENSE-DATA-CC-BY-4.0.txt

The four CSV files are unmodified source tables. Customer_Order.csv and
Picking_Wave.csv use semicolons and UTF-8 with a byte-order mark;
Support_Points_Navigation.csv uses semicolons; Storage_Location.csv uses commas.

Customer_Order.csv
------------------
codCustomer: source customer identifier.
orderNumber: source order identifier.
orderToCollect: order collection sequence.
Reference: product reference.
Size (US): source shoe-size code.
quantity (units): number of ordered items.
creationDate: order creation timestamp.
waveNumber: picking-wave identifier.
operator: source operator identifier, excluded from policy inputs.

Picking_Wave.csv
----------------
waveNumber: picking-wave identifier.
reference: product reference.
Size (US): source shoe-size code.
quantityToPick (units): source quantity field.
locations: source storage-location identifier.
operator: source operator identifier, excluded from policy inputs.
Repeated rows are retained as distinct unit tasks by the study preprocessing.

Storage_Location.csv
--------------------
originalLocation: storage-location identifier used to join the picking table.
position: source coordinate description.
x, y, z: source spatial coordinates; z also identifies the rack level.
The simulation converts x and y to its grid as specified in the manuscript.

Support_Points_Navigation.csv
-----------------------------
points_specified: navigation-point coordinates in (x, y, z) form.
labels: navigation-point labels.

Derived data
------------
../processed/tasks.csv and waves.csv are the model inputs.
../cleaned/ contains the filtered source tables and exclusion audit.
Filtering retains complete waves with valid coordinates, manual rack levels
1 or 2, and matching item demand after harmonising known half-size codes.
The retained dataset contains 5,661 waves and 130,690 unit tasks.

Attribution: Rodrigo Furlan de Assis, the dataset title, version and DOI above
must accompany redistribution. The derived tables are identified as modified
data in their README; the four CSV files in this directory are unchanged.
