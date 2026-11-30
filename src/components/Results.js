import React, { useCallback, useEffect, useState } from 'react';
import axios from 'axios';
import Plot from 'react-plotly.js';
import {
  Alert,
  Box,
  Button,
  FormControl,
  InputLabel,
  MenuItem,
  Paper,
  Select,
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableRow,
  Typography,
} from '@mui/material';

const SYNTH_COLS = [
  ['event_f1', 'Event F1'],
  ['mean_detection_delay_h', 'Delay (h)'],
  ['false_alarms_per_month', 'FA / month'],
  ['precision', 'Precision'],
  ['recall', 'Recall'],
  ['n_flags', 'Flags'],
];

const REAL_COLS_FLAGS = [
  ['n_flags', 'Flags'],
  ['test_flag_rate', 'Test flag rate'],
];

const REAL_COLS_LOG = [
  ['n_flags', 'Flags'],
  ['test_flag_rate', 'Test flag rate'],
  ['construction_recall', 'Log recall'],
  ['construction_events_detected', 'Log events hit'],
  ['event_f1', 'Event F1 vs log'],
  ['false_alarms_per_month', 'FA / month vs log'],
];

function fmt(v) {
  if (v == null || Number.isNaN(Number(v))) {
    return '—';
  }
  const n = Number(v);
  if (Math.abs(n) >= 1000 || (Math.abs(n) > 0 && Math.abs(n) < 0.001)) {
    return n.toExponential(2);
  }
  return n.toFixed(3);
}

function ModelGraph({ name, timestamps, strain, flags, code }) {
  const ts = timestamps || [];
  const y = strain || [];
  const fl = flags || [];
  const fx = [];
  const fy = [];
  ts.forEach((t, i) => {
    if (fl[i]) {
      fx.push(t);
      fy.push(y[i]);
    }
  });
  return (
    <Box sx={{ mb: 3 }}>
      <Typography variant="subtitle1">{name}</Typography>
      <Plot
        data={[
          {
            x: ts,
            y,
            type: 'scatter',
            mode: 'lines',
            name: 'strain',
            line: { color: '#2ca02c', width: 1 },
          },
          {
            x: fx,
            y: fy,
            type: 'scatter',
            mode: 'markers',
            name: 'flag',
            marker: { color: '#d62728', size: 8, symbol: 'x' },
          },
        ]}
        layout={{
          height: 280,
          margin: { t: 24, r: 16, b: 40, l: 48 },
          xaxis: { title: 'Time' },
          yaxis: { title: 'Strain' },
          legend: { orientation: 'h', y: 1.12 },
        }}
        style={{ width: '100%' }}
        useResizeHandler
      />
      {code && (
        <Box
          component="pre"
          sx={{
            p: 1.5,
            bgcolor: '#111',
            color: '#e8e8e8',
            overflow: 'auto',
            fontSize: 12,
            borderRadius: 1,
            maxHeight: 280,
          }}
        >
          {code}
        </Box>
      )}
    </Box>
  );
}

function ModelTable({ rows, columns }) {
  return (
    <Table size="small">
      <TableHead>
        <TableRow>
          <TableCell>Model</TableCell>
          {columns.map(([k, lab]) => (
            <TableCell key={k} align="right">{lab}</TableCell>
          ))}
        </TableRow>
      </TableHead>
      <TableBody>
        {rows.map(([name, m]) => (
          <TableRow key={name}>
            <TableCell>{name}</TableCell>
            {columns.map(([k]) => (
              <TableCell key={k} align="right">
                {m.error ? (k === columns[0][0] ? m.error : '—') : fmt(m[k])}
              </TableCell>
            ))}
          </TableRow>
        ))}
      </TableBody>
    </Table>
  );
}

export default function Results() {
  const [status, setStatus] = useState(null);
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const [site, setSite] = useState('grant');
  const [sensor, setSensor] = useState('Strain(5)');
  const [deep, setDeep] = useState(true);
  const [codes, setCodes] = useState({});

  const load = useCallback(async () => {
    try {
      const { data } = await axios.get('/api/results');
      setStatus(data);
      if (data.latest) {
        setResult(data.latest);
      }
      setError('');
    } catch (err) {
      setError(err.response?.data?.detail || err.message || 'API not reachable');
    }
  }, []);

  useEffect(() => {
    load();
    axios.get('/api/models/source').then(({ data }) => setCodes(data || {})).catch(() => {});
  }, [load]);

  const run = async () => {
    setBusy(true);
    setError('');
    try {
      const { data } = await axios.post('/api/pipeline/run', {
        site,
        sensor,
        include_deep: deep,
      }, { timeout: 1800000 });
      setResult(data);
    } catch (err) {
      setError(err.response?.data?.detail || err.message || 'Run failed');
    } finally {
      setBusy(false);
      load();
    }
  };

  const synth = result?.evaluation?.synthetic;
  const real = result?.evaluation?.real;
  const synthRows = Object.entries(synth?.models || result?.models || {});
  const realRows = Object.entries(real?.models || {});
  const realCols = (real?.kind === 'ironton_construction_log' || real?.kind === 'grant_strain5')
    ? REAL_COLS_LOG
    : REAL_COLS_FLAGS;

  return (
    <Box sx={{ p: 3, pt: 10, maxWidth: 1200, mx: 'auto' }}>
      <Typography variant="h4" gutterBottom>
        Experiment results
      </Typography>
      <Typography color="text.secondary" sx={{ mb: 2 }}>
        Two separate scores. A is a lab test with fake bumps. B is the recorded
        field series with nothing added.
      </Typography>

      {error && <Alert severity="error" sx={{ mb: 2 }}>{error}</Alert>}

      <Paper sx={{ p: 2, mb: 3 }}>
        <Typography variant="subtitle1" gutterBottom>Datasets</Typography>
        {(status?.datasets || []).map((d) => (
          <Typography key={d.id} variant="body2">
            {d.label || d.id}: {d.exists ? 'ready' : 'missing'}
            {d.tmin ? ` · ${String(d.tmin).slice(0, 10)} → ${String(d.tmax).slice(0, 10)}` : ''}
            {' '}({d.path})
          </Typography>
        ))}
      </Paper>

      <Box sx={{ display: 'flex', gap: 2, mb: 3, flexWrap: 'wrap', alignItems: 'center' }}>
        <FormControl size="small" sx={{ minWidth: 140 }}>
          <InputLabel>Site</InputLabel>
          <Select value={site} label="Site" onChange={(e) => setSite(e.target.value)}>
            <MenuItem value="grant">Grant (2007 dataaaa1)</MenuItem>
            <MenuItem value="ironton">Ironton B27 (2015–16)</MenuItem>
            <MenuItem value="ironton_pier2">Ironton Pier 2</MenuItem>
          </Select>
        </FormControl>
        <FormControl size="small" sx={{ minWidth: 160 }}>
          <InputLabel>Sensor</InputLabel>
          <Select value={sensor} label="Sensor" onChange={(e) => setSensor(e.target.value)}>
            {['Strain(1)', 'Strain(2)', 'Strain(5)', 'Strain(6)'].map((s) => (
              <MenuItem key={s} value={s}>{s}</MenuItem>
            ))}
          </Select>
        </FormControl>
        <FormControl size="small" sx={{ minWidth: 160 }}>
          <InputLabel>Models</InputLabel>
          <Select
            value={deep ? 'deep' : 'base'}
            label="Models"
            onChange={(e) => setDeep(e.target.value === 'deep')}
          >
            <MenuItem value="base">Baselines</MenuItem>
            <MenuItem value="deep">Baselines + deep</MenuItem>
          </Select>
        </FormControl>
        <Button variant="contained" onClick={run} disabled={busy}>
          {busy ? 'Running…' : 'Run experiment'}
        </Button>
      </Box>

      {result && (
        <>
          <Typography variant="body2" sx={{ mb: 2 }}>
            {result.site} {result.sensor} · {result.n_points} points
            {result.scheme
              ? ` · rolling ${result.scheme.train_days}d train / ${result.scheme.hold_days}d hold-out / ${result.scheme.test_days}d test (${result.n_windows} blocks)`
              : ` · ${result.n_windows} windows`}
          </Typography>

          <Paper sx={{ p: 2, mb: 3 }}>
            <Typography variant="h6" gutterBottom>
              {synth?.title || 'A. Lab test — synthetic bumps'}
            </Typography>
            <Alert severity="warning" sx={{ mb: 2 }}>
              {synth?.note
                || 'These metrics are only for four fake events written onto the test split. They are not the real Strain(5) episode.'}
            </Alert>
            <Typography variant="body2" sx={{ mb: 1 }}>
              Injected events: {synth?.n_injected ?? (result.injected_events || []).length}
              {' · '}
              Optuna k (on fakes): {result.optuna?.k != null ? Number(result.optuna.k).toFixed(2) : '—'}
              {' · '}
              z-score F1 by seed (on fakes): {(result.zscore_f1_by_seed || []).map((v) => Number(v).toFixed(2)).join(', ') || '—'}
            </Typography>
            <ModelTable rows={synthRows} columns={SYNTH_COLS} />
            {(result.plots?.timestamps || []).length > 0 && Object.keys(result.plots.flags_synthetic || {}).map((name) => (
              <ModelGraph
                key={`a-${name}`}
                name={`${name} — lab (injected series)`}
                timestamps={result.plots.timestamps}
                strain={result.plots.strain_synthetic}
                flags={result.plots.flags_synthetic[name]}
                code={null}
              />
            ))}
          </Paper>

          <Paper sx={{ p: 2, mb: 3 }}>
            <Typography variant="h6" gutterBottom>
              {real?.title || 'B. Field series — no synthetic bumps'}
            </Typography>
            <Alert severity="info" sx={{ mb: 2 }}>
              {real?.note
                || 'Uninjected series. Do not compare Event F1 here unless a construction log is used.'}
            </Alert>
            {realRows.length > 0 ? (
              <ModelTable rows={realRows} columns={realCols} />
            ) : (
              <Typography variant="body2">
                Re-run the experiment to fill this table (older jobs only stored one mixed table).
              </Typography>
            )}
            {(result.plots?.timestamps || []).length > 0 && Object.keys(result.plots.flags_field || {}).map((name) => (
              <ModelGraph
                key={`b-${name}`}
                name={`${name} — field (no injection)`}
                timestamps={result.plots.timestamps}
                strain={result.plots.strain}
                flags={result.plots.flags_field[name]}
                code={codes[name]}
              />
            ))}
          </Paper>

          {result.multi_sensor?.per_feature_mse && (
            <Paper sx={{ p: 2, mb: 3 }}>
              <Typography variant="subtitle2">Multi-sensor per-feature MSE (separate from A/B)</Typography>
              {Object.entries(result.multi_sensor.per_feature_mse).map(([k, v]) => (
                <Typography key={k} variant="body2">{k}: {Number(v).toExponential(3)}</Typography>
              ))}
            </Paper>
          )}
        </>
      )}
    </Box>
  );
}
