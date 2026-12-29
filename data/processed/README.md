\# Processed Data Notes



\## Gas-side surface reference



`gas\_surface\_reference.csv` contains coordinates in metres and CFD gas-side static temperature in Kelvin.



Columns:



\- `x\_m`, `y\_m`, `z\_m`: 3D coordinates in metres

\- `T\_gas\_K`: gas-side static temperature in Kelvin

\- `source\_file`: source CFD file name

\- `blade\_row`: source blade-row identifier



This is gas-side fluid temperature. It is not blade metal temperature. The source data has no transient time values, and its wall-temperature values are zero. Do not use this file as measured blade-wall temperature or as a complete `x, y, z, t, T` dataset.



`gas\_surface\_reference\_summary.json` records the row counts, units, temperature range, and these limitations.



The source CSV is from the shared AeroTwin repository at data/processed/hpt\_surface\_flow.csv. Its summary lists the original CFD files.
The provided hpt\_stage1\_rotor.igs file is a stage-one rotor CAD reference. Its IGES header lists the unit as inches. Its coordinate alignment with hpt.STL and the processed blade points is not yet confirmed.

