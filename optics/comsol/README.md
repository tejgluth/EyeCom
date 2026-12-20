# COMSOL scan workflow

1. Open the waveguide coupler model and select the wavelength or angle study.
2. Export the table with columns `wavelength_nm,coupling_efficiency` to CSV.
3. Load the CSV rows and run:

```python
from optics.comsol.scan_analysis import summarize_scan
import csv

with open("scan.csv", newline="") as handle:
    print(summarize_scan(csv.DictReader(handle)))
```

`example_scan.csv` is a small sample export used by the unit tests. The analysis reports peak wavelength, peak efficiency, peak and worst insertion loss in dB, and the full width at half maximum of the coupling curve.
