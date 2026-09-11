# Full Debug/Implementation Report (Brent-Spence Project)

This file is the consolidated record of what was implemented, debugged, changed, and why, across backend + models + frontend for the bridge strain anomaly detection workflow.

---

## 1) Current system definition (final behavior)

### 1.1 Models supported
- **Feedforward Autoencoder** (existing, retained)
- **LSTM Autoencoder** (added)
- **Isolation Forest** (was added, then removed by request)

### 1.2 Inputs/features used for anomaly detection
- **Strain + Temperature** are used as model inputs (**temperature-aware** anomaly detection).
- Temperature is paired to a strain sensor by column mapping:
  - `Strain(x)` ↔ `TT(x)` (e.g., `Strain(1)` with `TT(1)`).

### 1.3 Training/testing data rule
- **Training set**: all CSV files inside the **training folder**
- **Testing set**: the CSV file(s) inside the **testing folder**
- Backend is designed to read from disk on each run; container restarts were used to guarantee fresh reads after file replacements.

### 1.4 Baseline calibration rule (backend)
- **Calibration is applied per file, independently**, based on each sensor’s **first valid strain value** in that file.
- Calibrated strain is used for **model training and inference**:
  - `calibrated_strain = raw_strain - baseline(first_valid_strain_in_that_file)`
- Baselines are tracked and returned so the UI can display what was used.

### 1.5 Threshold rule (final tuning)
- Thresholding for both models was repeatedly tuned to reduce false positives on “healthy” data.
- The final direction was explicitly to **loosen** detection bounds (not tighten).
- Exact threshold implementation details live in:
  - `backend/model/autoencoder.py`
  - `backend/model/lstm_autoencoder.py`

### 1.6 Frontend visualization (MOM)
For a selected sensor:
- **Reconstruction error vs time** (with threshold line)
- **Temperature vs time**
- **Strain vs time**
  - **Important**: Strain plot shows **original raw (uncalibrated)** strain values (display-only), while models still operate on calibrated values.

---

## 2) What we debugged (root causes and decisions)

### 2.1 “Healthy data” showing anomalies
**Observed**
- Many points flagged as anomalies even when data looked healthy.

**Primary cause**
- **Distribution shift / baseline drift** between training and testing datasets:
  - Different absolute offsets across months/conditions (e.g., July vs October),
  - Temperature and operational differences shifting strain baseline.

**Mitigation chosen**
- Make the pipeline **temperature-aware** and apply **baseline calibration** to remove file-specific offsets.
- Loosen thresholds to reduce false positives.

### 2.2 “Is it calibrated?” + baseline reporting mismatches
**Observed**
- Calibration status/baselines were confusing and at times shown incorrectly (e.g., baseline reported as `0`).

**Cause**
- Reporting bug: baselines weren’t always captured from the actual first value used for calibration.

**Fix**
- Baselines are now stored from the first valid value per file/sensor and returned in the API response for UI display.

### 2.3 Backend not reflecting updated testing file
**Observed**
- User repeatedly replaced the testing CSV and needed backend to always use latest version.

**Mitigation**
- Ensure code reads test file(s) from disk during the request.
- Container restarts were used as a practical guarantee to pick up the newest file, depending on mount/caching behavior.

---

## 3) Backend changes (what exactly was changed)

### 3.1 `backend/app.py` (Flask API, data loading, training/testing, response)

#### A) Added temperature-aware data extraction
- Read strain columns `Strain(x)` and matching temperature `TT(x)` from CSV rows.
- Skip invalid sentinel values (e.g., `-9999.0`) and missing values.

#### B) Multi-file training + testing logic
- Training data is built from **all** files in training folder.
- Testing data is built from file(s) in testing folder.
- Data is organized by sensor so each sensor is evaluated with its own model (**no cross-mixing**).

#### C) Per-file baseline calibration
- For each file, compute baseline per strain sensor:
  - baseline = first valid strain value for that sensor in that file
- Store calibrated values in the main pipeline for modeling.

#### D) Baseline reporting returned to frontend
- Response includes calibration info (applied/method/baselines) so UI can show what happened.

#### E) Model selection: `model_type`
- API reads `model_type` from request query parameter:
  - `autoencoder` or `lstm` (case-insensitive)

#### F) Return raw (uncalibrated) strain for plotting
- While still using calibrated strain internally, testing data rows store `raw_strain_value`.
- For anomaly score entries, `strain_value` returned is set to the **raw** strain value (so the UI plot shows original strain vs time).

---

## 4) Model changes (what exactly was changed)

### 4.1 `backend/model/autoencoder.py` (existing feedforward AE)
**Key changes**
- Input dimension updated to include temperature.
- Sequence preparation updated to generate `[strain, temperature]` feature windows.
- Threshold computation logic adjusted multiple times; final direction: **looser bounds** to reduce false positives.

### 4.2 `backend/model/lstm_autoencoder.py` (new)
**What it is**
- LSTM encoder/decoder sequence model for time series reconstruction.

**Key changes**
- Uses sequences of paired features: `[strain, temperature]`.
- Optimized to reduce API runtime (smaller/fewer layers, tuned batch size/epochs/sequence length, tuned learning rate).
- Threshold computation also adjusted; final direction: **looser bounds** to reduce false positives.

### 4.3 `backend/model/isolation_forest.py`
**Lifecycle**
- Implemented per request, then removed per request.

---

## 5) Frontend changes (MOM UI)

### 5.1 `src/components/MOM.js`
**Key UI additions**
- Dropdown to choose model: Autoencoder vs LSTM Autoencoder.
- Temperature vs time plot.
- Strain vs time plot.
- Calibration info display (training/testing baselines).
- Extended request timeout to accommodate slower model runs.

**Important display rule**
- Strain plot is **original (uncalibrated)** strain values (display).

---

## 6) Infra/config changes

### 6.1 `nginx.conf`
- Increased proxy timeouts for `/api/` to avoid 502/504 during longer ML runs.

---

## 7) Error/fix timeline (what broke and how it was fixed)

### 7.1 Import error
- **Error**: `ModuleNotFoundError: No module named 'autoencoder'`
- **Fix**: changed imports to `from model.autoencoder import ...` in model files.

### 7.2 Missing variable
- **Error**: `NameError: name 'model_type' is not defined`
- **Fix**: define from request at start of MOM endpoint.

### 7.3 Timeouts
- **Errors**: `502/504 Gateway Timeout` with LSTM
- **Fixes**:
  - LSTM compute optimizations (architecture + training params),
  - Nginx proxy timeouts increased,
  - Frontend Axios timeout increased.

### 7.4 Multi-file refactor bugs
- **Error**: `NameError: name 'training_data' is not defined`
- **Fix**: correctly define and populate `training_data`/`testing_data` lists during file loops.

### 7.5 Missing raw strain field
- **Error**: `KeyError: 'raw_strain_values'`
- **Fix**: ensure `raw_strain_value` is stored per row and `raw_strain_values` is created in `test_data_by_sensor`.

### 7.6 Baseline showed as 0
- **Observed**: baseline values displayed as `0` even when data wasn’t 0
- **Fix**: store and return the actual first valid values used for calibration.

---

## 8) Verification checklist (what to check to confirm everything is correct)

### 8.1 Data ingestion
- Training uses all files in training folder.
- Testing uses file(s) in testing folder.
- Each sensor has temperature values aligned with strain points.

### 8.2 Calibration correctness
- For each file and each strain sensor, baseline equals that sensor’s first valid strain value.
- Calibrated series starts near 0 (for that file).
- API response contains baseline lists per sensor for training/testing.

### 8.3 Plot correctness
- Reconstruction error plot: based on model’s MSE.
- Temperature plot: raw temperature values from `TT(x)`.
- Strain plot: **raw strain values** (uncalibrated).

### 8.4 Model selection
- Dropdown switches between `autoencoder` and `lstm` results.

### 8.5 “Testing file changed” behavior
- Replace the testing CSV file and rerun MOM:
  - If results don’t change, restart backend container and rerun.

---

## 9) Where to look in code (quick index)
- **Backend API & pipeline**: `backend/app.py`
- **Feedforward AE**: `backend/model/autoencoder.py`
- **LSTM AE**: `backend/model/lstm_autoencoder.py`
- **Frontend MOM UI**: `src/components/MOM.js`
- **Nginx proxy config**: `nginx.conf`
- **Model documentation**: `backend/model/README.md`

---

## 10) Notes / design intent (why it’s built this way)

### 10.1 Why temperature-aware?
Strain can vary strongly with temperature. Modeling strain without temperature makes normal thermal cycles look anomalous.

### 10.2 Why calibrate per-file (independent)?
Different datasets can start at different absolute baselines. Per-file calibration reduces false positives caused by offsets.

### 10.3 Why show raw strain in the plot?
Even if models use calibrated strain for stability, operators want to see the *true* absolute strain levels over time.

