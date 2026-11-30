import React, { useEffect, useRef, useState } from 'react';
import {
  Box,
  Button,
  Chip,
  CircularProgress,
  Paper,
  TextField,
  Typography,
  Alert,
  Stack,
  Divider,
} from '@mui/material';
import SendIcon from '@mui/icons-material/Send';
import axios from 'axios';

const EXAMPLE_PROMPTS = [
  'What is the CR1000XE and what does it do?',
  'How does the LSTM autoencoder detect anomalies?',
  'What threshold was used on the U.S. Grant Bridge?',
  'What does the /api/plot-data endpoint return?',
];

const TriageChat = () => {
  const [messages, setMessages] = useState([
    {
      role: 'assistant',
      content:
        'Ask about the thesis (hardware, models, Grant, Ironton, web API). Answers use only the local thesis index.',
    },
  ]);
  const [input, setInput] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const [docs, setDocs] = useState([]);
  const [status, setStatus] = useState(null);
  const bottomRef = useRef(null);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const [h, d] = await Promise.all([
          axios.get('/api/triage/health'),
          axios.get('/api/triage/documents'),
        ]);
        if (!cancelled) {
          setStatus(h.data);
          setDocs(d.data.documents || []);
        }
      } catch (err) {
        if (!cancelled) {
          setError(err.response?.data?.error || err.message);
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, busy]);

  const sendMessage = async (text) => {
    const message = (text || input || '').trim();
    if (!message || busy) return;
    setError(null);
    setInput('');
    setMessages((prev) => [...prev, { role: 'user', content: message }]);
    setBusy(true);
    try {
      const { data } = await axios.post(
        '/api/triage/chat',
        { message },
        { timeout: 180000 },
      );
      setMessages((prev) => [
        ...prev,
        {
          role: 'assistant',
          content: data.answer || data.error || 'No answer returned.',
          mode: data.mode,
          degraded_mode: data.degraded_mode,
          reason: data.reason,
        },
      ]);
    } catch (err) {
      const msg = err.response?.data?.error || err.message;
      setError(msg);
      setMessages((prev) => [
        ...prev,
        { role: 'assistant', content: `Error: ${msg}` },
      ]);
    } finally {
      setBusy(false);
    }
  };

  return (
    <Box sx={{ maxWidth: 1100, mx: 'auto', mt: '5.5rem', px: 2, pb: 4 }}>
      <Typography variant="h4" sx={{ fontWeight: 600, color: '#2c3e50', mb: 0.5 }}>
        Triage Chat
      </Typography>
      <Typography variant="body1" color="text.secondary" sx={{ mb: 2 }}>
        Local thesis RAG — llama3.2:3b, nomic-embed-text, 300-word children / 60-word
        overlap, small-to-big parents. No cloud, no uploads.
      </Typography>

      {status && (
        <Alert
          severity={status.degraded_mode || !status.ollama_ok || status.index_ok === false ? 'warning' : 'success'}
          sx={{ mb: 2 }}
        >
          {status.degraded_mode || !status.ollama_ok ? (
            <>
              Ollama not ready ({status.reason || 'unreachable'}) at {status.ollama_base} /{' '}
              {status.ollama_model}.
            </>
          ) : (
            <>
              Ollama connected ({status.ollama_base} / {status.ollama_model} ·{' '}
              {status.ollama_embed_model}).
            </>
          )}
          {status.index_error ? ` Index: ${status.index_error}` : ''}
          {' '}
          {(docs || []).map((d) => `${d.name} (${d.chunks} parents)`).join(', ')}
        </Alert>
      )}
      {error && (
        <Alert severity="error" sx={{ mb: 2 }} onClose={() => setError(null)}>
          {error}
        </Alert>
      )}

      <Paper
        elevation={0}
        sx={{
          border: '1px solid #e0e0e0',
          borderRadius: 2,
          height: 'min(62vh, 640px)',
          display: 'flex',
          flexDirection: 'column',
          overflow: 'hidden',
          bgcolor: '#fafbfc',
        }}
      >
        <Box sx={{ flex: 1, overflowY: 'auto', p: 2 }}>
          {messages.map((m, i) => (
            <Box
              key={i}
              sx={{
                display: 'flex',
                justifyContent: m.role === 'user' ? 'flex-end' : 'flex-start',
                mb: 1.5,
              }}
            >
              <Box
                sx={{
                  maxWidth: '85%',
                  px: 1.75,
                  py: 1.25,
                  borderRadius: 2,
                  bgcolor: m.role === 'user' ? '#353849' : '#fff',
                  color: m.role === 'user' ? '#fff' : '#2c3e50',
                  border: m.role === 'user' ? 'none' : '1px solid #e6e8eb',
                  whiteSpace: 'pre-wrap',
                  fontSize: '0.95rem',
                  lineHeight: 1.5,
                }}
              >
                {m.content}
              </Box>
            </Box>
          ))}
          {busy && (
            <Stack direction="row" spacing={1} alignItems="center" sx={{ color: 'text.secondary' }}>
              <CircularProgress size={18} />
              <Typography variant="body2">Retrieving from the thesis…</Typography>
            </Stack>
          )}
          <div ref={bottomRef} />
        </Box>

        <Divider />
        <Box sx={{ p: 1.5, bgcolor: '#fff' }}>
          <Stack direction="row" spacing={1} sx={{ mb: 1 }} flexWrap="wrap" useFlexGap>
            {EXAMPLE_PROMPTS.map((p) => (
              <Chip
                key={p}
                label={p}
                size="small"
                onClick={() => sendMessage(p)}
                disabled={busy}
                sx={{ cursor: 'pointer' }}
              />
            ))}
          </Stack>
          <Stack direction="row" spacing={1}>
            <TextField
              fullWidth
              size="small"
              placeholder="Ask about hardware, models, results, or the web API…"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault();
                  sendMessage();
                }
              }}
              disabled={busy}
            />
            <Button
              variant="contained"
              endIcon={<SendIcon />}
              onClick={() => sendMessage()}
              disabled={busy || !input.trim()}
              sx={{ bgcolor: '#353849', '&:hover': { bgcolor: '#2a2d3a' } }}
            >
              Send
            </Button>
          </Stack>
        </Box>
      </Paper>
    </Box>
  );
};

export default TriageChat;
