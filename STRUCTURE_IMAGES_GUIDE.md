# Structure Images Guide

This guide explains how to add structure images that change based on Monitor dropdown selections and Chart tab selections.

## Image Naming Convention

### For Monitor Dropdown Options

Place images in the `public/` folder with the following names:

- **Pier 1**: `pier1.png` (or `.jpg`, `.jpeg`)
- **Pier 4**: `pier4.png`
- **Compare Piers**: `compare_piers.png`
- **Upper Superstructure**: `upper_superstructure.png`
- **Lower Superstructure**: `lower_superstructure.png`
- **Pylon 2 Left Leg**: `pylon2_left_leg.png` (main image, but see Pylon 2 Board section below)
- **Pylon 2 Right Leg**: `pylon2_right_leg.png` (main image, but see Pylon 2 Board section below)
- **Pylon 3 Left Leg**: `pylon3_left_leg.png`
- **Pylon 3 Right Leg**: `pylon3_right_leg.png`

### For Pylon 2 Board (Left Leg & Right Leg)

The Pylon 2 sections have a separate board with tabs. Place images in the `public/` folder with these exact names:

**For Navigation Tab:**
- Left Leg: `pylon 2 left leg nav.png`
- Right Leg: `pylon 2 right leg nav.png` (will fallback to left leg image if not found)

**For Elev 768.9 Tab:**
- Left Leg: `pylon 2 left leg elev 768.png`
- Right Leg: `pylon 2 right leg elev 768.png` (will fallback to left leg image if not found)

**For Elev 601.9 Tab:**
- Both Legs: `pylon 2: elev 601.png` (shared image)

**For Elev 529.5 Tab:**
- Left Leg: `pylon 2 left leg elev 529.png`
- Right Leg: `pylon 2 right leg elev 529.png` (will fallback to left leg image if not found)

**For Elev 469.6 Tab:**
- Left Leg: `pylon 2 left leg elev 469.png`
- Right Leg: `pylon 2 right leg elev 469.png` (will fallback to left leg image if not found)

**For Other Tab:**
- Both Legs: `pylon 2 both legs: other sensors (slow-speed).png` (shared image)

### For Chart Tabs (SS.A, SS.B, SS.C, etc.)

Place images in the `public/` folder with the following names:

- **Navigation**: `navigation.png`
- **Super Structures**: `super_structures.png`
- **SS.A**: `ss_a.png`
- **SS.B**: `ss_b.png`
- **SS.C**: `ss_c.png`
- **SS.D**: `ss_d.png`
- **SS.E**: `ss_e.png`
- **SS.F**: `ss_f.png`
- **SS.G**: `ss_g.png`
- **SS.H**: `ss_h.png`
- **SS.I**: `ss_i.png`

## How It Works

1. **Monitor Dropdown**: When you select a different option from the Monitor dropdown (e.g., "Pier 1", "Pier 4"), the corresponding structure image will automatically display.

2. **Chart Tabs**: When you click on different tabs (e.g., SS.A, SS.B, SS.C), the structure image will change to show the relevant structure for that tab.

3. **Pylon 2 Board**: When you select "Pylon 2 Left Leg" or "Pylon 2 Right Leg" from the Monitor dropdown, a separate board appears with tabs for:
   - Navigation
   - Elev 768.9
   - Elev 601.9
   - Elev 529.5
   - Elev 469.6
   - Other
   
   The structure image changes automatically when you switch between these tabs.

4. **Fallback**: If an image file doesn't exist, the system will automatically fall back to:
   - For Pylon 2 Right Leg: First tries right leg specific image, then falls back to left leg image, then to default bridge rendering
   - For other sections: Falls back to the default bridge rendering image (`new_bridge_rendering.png`)

## Supported Image Formats

- PNG (`.png`) - Recommended
- JPEG (`.jpg`, `.jpeg`)
- Any format supported by web browsers

## Image Recommendations

- **Size**: Recommended max width: 1400px
- **Aspect Ratio**: Flexible, but images will be displayed with max height of 350px
- **File Size**: Keep images optimized for web (under 500KB recommended)

## Examples

### Example 1: Adding an image for "Pier 1"
1. Name your image file: `pier1.png`
2. Place it in the `public/` folder
3. The image will automatically appear when "Pier 1" is selected from the Monitor dropdown

### Example 2: Adding an image for the "SS.A" tab
1. Name your image file: `ss_a.png`
2. Place it in the `public/` folder
3. The image will automatically appear when the "SS.A" tab is selected

### Example 3: Adding an image for Pylon 2 Right Leg - Elev 529.5
1. Name your image file: `pylon 2 right leg elev 529.png` (exact name with spaces)
2. Place it in the `public/` folder
3. The image will automatically appear when:
   - "Pylon 2 Right Leg" is selected from the Monitor dropdown
   - "Elev 529.5" tab is clicked

### Example 4: Current Pylon 2 Images (Already in public folder)
The following images are already available:
- `pylon 2 left leg nav.png` - Navigation tab for left leg
- `pylon 2 left leg elev 529.png` - Elev 529.5 tab for left leg
- `pylon 2 left leg elev 469.png` - Elev 469.6 tab for left leg
- `pylon 2: elev 601.png` - Elev 601.9 tab (shared for both legs)
- `pylon 2 both legs: other sensors (slow-speed).png` - Other tab (shared for both legs)

**Note**: Right leg specific images can be added following the same naming pattern (replace "left" with "right" in the filename).
