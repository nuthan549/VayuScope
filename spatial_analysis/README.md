# Spatial Analysis - Interpolation Results

This folder contains the outputs from the spatial interpolation analysis (Notebook 11_TBP_Spatial_Interpolation.ipynb).

## Files Generated

When you run the spatial interpolation notebook, this folder will contain:

1. **interpolation_grid.npz** - NumPy compressed array with interpolated pollution values on a 50x50 grid
2. **heatmaps/** subfolder with:
   - pollution_heatmaps.png - Static heatmap visualization
   - o3_interactive_heatmap.html - Interactive O3 heatmap
   - no2_interactive_heatmap.html - Interactive NO2 heatmap

## Purpose

These files enable you to:
- Predict pollution levels at any latitude/longitude in Delhi NCR
- Visualize pollution hotspots across the region
- Create city-wide pollution maps
- Support GPS-based predictions for mobile apps

## Usage

The interpolation results are automatically generated when you run:
```python
# In Jupyter notebook
%run 11_TBP_Spatial_Interpolation.ipynb
```

The heatmaps can be viewed in any web browser.

## Grid Specifications

- **Coverage Area**: Delhi NCR region (28.4°N - 28.9°N, 77.0°E - 77.3°E)
- **Grid Resolution**: 50×50 points (2500 total prediction points)
- **Method**: Inverse Distance Weighting (IDW) with power=2
- **Distance Metric**: Haversine formula (accounts for Earth's curvature)

## Note

This folder may be empty initially. Files will be created when you run the spatial interpolation notebook (11_TBP_Spatial_Interpolation.ipynb).
