1. Preprocessing

regridding: All datasets were aligned to the CHIRPS precipitation dataset using bilinear {
    URGENT: RECONSIDER THE INTERPOLATION METHOD. Consider the area-weighted averaging approach.
    Bilinear interpolation uses four neigbouring pixel values to the target grid's center, and is thus nor representetive of the mean NDVI value in the coarser target grid. i.e. a 5.5 x 5.5 km grid has roughly 400 250m grid. Using only 4 pixels to estimate the target grid's value drops ~99 % of the pixels that fall within the target grid, and sensitivity to QA/cloud is isolated to cells near the target's center
}
interpolation method.

a. CHIRPS:
source: https://developers.google.com/earth-engine/datasets/catalog/UCSB-CHC_CHIRPS_V3_PENTAD
citation: https://www.chc.ucsb.edu/data/chirps3

Description: 
- quasi global dataset from 1981 to near-present
- Spans 60 degrees North to 60 degrees South, and covers all longitudes
- combines satellite-based thermal infrared estimates with in-situ observations to produce a 0.05° gridded rainfall time series over land. CHIRPS V3 is available at daily, pentad, dekad, monthly and annual timesteps

GEE preprocessing:
- Pentadal precipitation datasets were aggregated into monthly sums, and exported in the GeoTiff format.


b. MODIS NDVI
NDVI datasets were acquired from MODIS Terra (https://developers.google.com/earth-engine/datasets/catalog/MODIS_061_MOD13Q1#description) and Aqua (https://developers.google.com/earth-engine/datasets/catalog/MODIS_061_MYD13Q1) Sensors.

- NDVI vegetation layer from MOD13Q1 V6.1 and MYD13Q1 V6.1 products. Documentation can be found here: https://lpdaac.usgs.gov/documents/103/MOD13_User_Guide_V6.pdf and here: https://ladsweb.modaps.eosdis.nasa.gov/filespec/MODIS/61/MOD13A2

- Each dataset has a temporal cadence of 16 days, combined together, the resulting merge has a temporal cadence of 8 days

GEE Preprocessing:
- Summary QA band was used to retain reliable pixels, and detailed QA band was further was used to mask for clouds, aerosols, snow, shadow, and retain land only pixels. The dataset was then aggregated into monthly means, and exported in GeoTiff format.

Local preprocessing:
- VCI and 3 month rolling mean (moving average) of VCI (VCI3M) was calculated using the monthly climatological minimum and maximum NDVI values, which were calculated independently for each spatial pixel using the training reference period (2002 - 2019).

Feature Engineering:
- Disparate county splits (distribution of ASAL & Humid counties is done across the train, validation & test splits)
sequence length is set to prediction months (default is 3) # seq_len = int(pred_months if expected_length is None else expected_length)
- Normalization statistics were computed exclusively from the train dataset (2002 - 2019) 

Pay keen attention to static features <static_flat = np.zeros((n_lat * n_lon, 0), dtype=np.float32)>


Model Architecture & Training:
Dropout (0.25) applied to both the recurrent layer, and the final hidden representation.
Dense features == '' (ReLu to introduce non-linearity. The model is performing regression: predicting one VCI or VCI3M value for each pixel sample.)
Hidden size == '' (Does the initialization differ when bidirectional = True?)
Number of layers == ''
Adam optimizer, lr = 0.001, huberloss function


