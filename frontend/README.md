# AeroTwin — 3D Mesh & Heatmap UI

## Overview

This module is my contribution to AeroTwin, a group project focused on Physics-Informed Neural Networks (PINNs) for turbine simulation.

My assigned responsibility is **3D Mesh & Heatmap UI (Member 4)**. The frontend provides an interactive 3D view of turbine blade geometry and visualises PINN-predicted surface temperature distributions.

## Technologies Used

- React
- Vite
- Three.js
- React Three Fiber
- Drei
- Python
- NumPy

## Features

### 1. 3D Turbine Blade Viewer
- Loads the original turbine blade STL model.
- Uses Three.js STLLoader for geometry loading.
- Centres and scales the geometry for visualisation.
- Supports interactive 3D viewing.

### 2. PINN Temperature Heatmap
- Loads exported surface geometry and predicted temperature values from JSON.
- Builds a 3D surface using vertex positions and triangle indices.
- Maps temperature values to vertex colours.
- Uses computed surface normals for lighting.

### 3. Temperature Colour Mapping

The heatmap uses a five-stop gradient:

- Blue
- Cyan
- Yellow
- Orange
- Red

### 4. Component Selection

The interface supports viewing:
- All sections
- Rotor 1
- Rotor 2
- Stator 1
- Stator 2

### 5. Component Inspector

Displays geometry and temperature information, including:
- Vertex count
- Triangle count
- Profile count
- Minimum temperature
- Maximum temperature
- Average temperature

### 6. View Toggle

Allows switching between the original turbine blade viewer and the PINN temperature heatmap.

## Project Structure

```text
AeroTwin/
├── frontend/
│   ├── public/
│   │   ├── models/
│   │   │   └── hpt.stl
│   │   └── pinn_surface_heatmap.json
│   └── src/
│       ├── components/
│       │   ├── TurbineBlade.jsx
│       │   └── TurbineHeatmap.jsx
│       └── App.jsx
└── src/
    └── pinn/
        └── export_surface.py
```

## PINN Surface Data Export

The Python export script prepares the surface data for frontend visualisation.

It processes turbine geometry, evaluates the PINN model at surface points, constructs vertex and triangle data, and exports the resulting information as JSON.

The frontend reads the exported data to render the temperature distribution.

## Setup and Run

### Prerequisites
- Node.js
- npm

### Install dependencies

From the frontend directory:

```bash
npm install
```

### Start development server

```bash
npm run dev
```

### Build for production

```bash
npm run build
```

## Current Visualisation Data

The current exported heatmap dataset contains:

- Vertices: 19,000
- Triangles: 30,000
- Minimum predicted temperature: approximately 397.82 K
- Maximum predicted temperature: approximately 2,033.39 K
- Average predicted temperature: approximately 1,330.85 K

These values describe the current exported dataset and may change when the model or data is updated.

## Limitations

- Heatmap values represent PINN predictions, not measured temperatures.
- Predictions have not yet been independently validated.
- The available training data has limitations, including missing blade-wall temperature and transient-time measurements.
- Exact geometric alignment between the original STL viewer and the separately generated heatmap surface still requires verification.

## Future Improvements

- Verify alignment between the STL geometry and PINN surface.
- Improve rendering performance for larger datasets.
- Expand component inspection and visualisation controls.
- Integrate the module more closely with the main AeroTwin application.

## Contribution

This module represents my individual contribution to the AeroTwin group project, focusing on the 3D turbine blade viewer, PINN temperature heatmap, component selection, and frontend visualisation.