Understand how the regridding methods work, both when upscaling and when downscaling

Relevance of load() and close() on ds, and when appropriate

As at now, regrid is complusory for the MODIS NDVI product

Static feature computation for era5-land yields ds with the shape (12, 112, 88). It is grouped by months before computing the mean.


engineer.py

Restructure the train-validate-test sets
modify to drop variables depending on the target variable, line 94
model name should be configurable