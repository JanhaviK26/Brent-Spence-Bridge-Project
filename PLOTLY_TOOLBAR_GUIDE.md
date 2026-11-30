# Plotly Graph Toolbar Icons Guide

This document explains the function of each icon in the Plotly interactive toolbar located at the top-right corner of the data visualization graphs.

## Toolbar Icons (Left to Right)

### 1. 📷 **Download Plot as PNG** (Camera Icon)
- **Function**: Saves the current graph as a PNG image file
- **Use Case**: Export the graph for reports, presentations, or documentation
- **Action**: Click to download the graph as a high-resolution PNG image

### 2. 🔍 **Zoom In** (Magnifying Glass with Plus)
- **Function**: Enables zoom mode to zoom into a specific area of the graph
- **Use Case**: Focus on a specific time period or data range
- **Action**: 
  - Click the icon to activate zoom mode
  - Click and drag on the graph to select the area you want to zoom into
  - The graph will zoom to show only the selected area

### 3. 🔍 **Zoom Out** (Magnifying Glass with Minus)
- **Function**: Zooms out to show more of the data
- **Use Case**: Return to a wider view after zooming in
- **Action**: Click to zoom out one level at a time

### 4. 📐 **Pan** (Crosshair/Plus Icon)
- **Function**: Allows you to move/pan around the graph when zoomed in
- **Use Case**: Navigate through the data when you've zoomed into a specific area
- **Action**: 
  - Click the icon to activate pan mode
  - Click and drag on the graph to move the view around

### 5. 🔄 **Box Select** (Square with Dashed Lines)
- **Function**: Select data points within a rectangular area
- **Use Case**: Highlight and analyze specific data points or time periods
- **Action**: 
  - Click the icon to activate box select mode
  - Click and drag to draw a rectangle around the data you want to select
  - Selected points will be highlighted

### 6. 🖊️ **Lasso Select** (Lasso/Freehand Icon)
- **Function**: Select data points by drawing a freehand shape around them
- **Use Case**: Select irregularly shaped groups of data points
- **Action**: 
  - Click the icon to activate lasso select mode
  - Click and drag to draw a freehand shape around the data points you want to select
  - Selected points will be highlighted

### 7. 📊 **Zoom** (Square with Arrows)
- **Function**: Zoom to fit the selected data or reset zoom
- **Use Case**: 
  - After selecting data with box or lasso select, zoom to show only selected points
  - Reset the view to show all data
- **Action**: 
  - Click to zoom to the selected area
  - Double-click on the graph to reset zoom (alternative method)

### 8. 🏠 **Autoscale** (House Icon)
- **Function**: Resets the graph to show all data with automatic axis scaling
- **Use Case**: Return to the default view after zooming, panning, or selecting
- **Action**: Click to reset both X and Y axes to show all data points

### 9. 🔄 **Reset Axes** (Square with Arrows in Circle)
- **Function**: Resets the axes to their original range
- **Use Case**: Undo any axis adjustments you've made
- **Action**: Click to restore the original axis ranges

### 10. 📋 **Toggle Spike Lines** (Grid/Crosshair Icon)
- **Function**: Shows/hides spike lines that help read exact values from the graph
- **Use Case**: Get precise X and Y values when hovering over data points
- **Action**: 
  - Click to toggle spike lines on/off
  - When enabled, moving your mouse over the graph shows vertical and horizontal lines indicating exact values

### 11. 📥 **Show closest data on hover** (Info Icon)
- **Function**: Displays data point information when hovering over the graph
- **Use Case**: See exact values, timestamps, and series names for data points
- **Action**: 
  - Click to toggle hover information on/off
  - When enabled, hovering over a data point shows a tooltip with detailed information

### 12. ☰ **Toggle Legend** (Three Horizontal Lines)
- **Function**: Shows or hides the legend
- **Use Case**: 
  - Hide legend to get more space for the graph
  - Show legend to identify different data series
- **Action**: Click to toggle the legend visibility

### 13. 🔒 **Compare Data on Hover** (Lock/Compare Icon)
- **Function**: Locks the hover tooltip to compare multiple data points
- **Use Case**: Compare values across different time points or series
- **Action**: 
  - Click to enable compare mode
  - Hover over different points to see multiple tooltips simultaneously

## Quick Reference

| Icon | Name | Shortcut |
|------|------|----------|
| 📷 | Download PNG | - |
| 🔍+ | Zoom In | - |
| 🔍- | Zoom Out | - |
| 📐 | Pan | - |
| 📦 | Box Select | - |
| 🖊️ | Lasso Select | - |
| 📊 | Zoom to Selection | - |
| 🏠 | Autoscale/Reset | Double-click graph |
| 🔄 | Reset Axes | - |
| 📋 | Toggle Spike Lines | - |
| 📥 | Hover Info | - |
| ☰ | Toggle Legend | - |
| 🔒 | Compare Data | - |

## Tips for Using the Toolbar

1. **Zooming**: Use the zoom tools to focus on specific time periods, especially when analyzing anomalies or specific events in your bridge monitoring data.

2. **Selecting Data**: Use box or lasso select to highlight specific data points, then use the zoom to selection button to focus on those points.

3. **Resetting View**: If you get lost in the graph, use the autoscale (house icon) or double-click anywhere on the graph to return to the full view.

4. **Exporting**: Use the download PNG button to save graphs for reports or presentations.

5. **Reading Values**: Enable spike lines and hover info to get precise readings from your strain and battery data.

## Note

In your current configuration, the following buttons are **removed** from the toolbar:
- `pan2d` (Pan tool) - removed to simplify the interface
- `lasso2d` (Lasso Select) - removed to simplify the interface

All other standard Plotly toolbar buttons are available for use.
