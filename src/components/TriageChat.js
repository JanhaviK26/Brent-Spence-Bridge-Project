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
import UploadFileIcon from '@mui/icons-material/UploadFile';
import axios from 'axios';

const EXAMPLE_PROMPTS = [
  'Why did Strain(3) spike in June 2016?',
  'Summarize what is causing the most flagged anomalies',
  'What construction events overlap Strain(1) in summer 2016?',
  'What hardware is on the bridge according to the knowledge base?',
];

const TriageChat = () => {
  const [messages, setMessages] = useState([
    {
      role: 'assistant',
      content:
        'Bridge triage agent ready. Ask about anomalies, construction activity, or the knowledge-base docs. I use tools over construction logs, model_comparison CSVs, correlated sensors, and uploaded PDFs/DOCX.',
    },
  ]);
  const [input, setInput] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const [docs, setDocs] = useState([]);
  const [status, setStatus] = useState(null);
  const [uploading, setUploading] = useState(false);
  const bottomRef = useRef(null);
  const fileRef = useRef(null);

  const refreshMeta = async () => {
    try {
      const [h, d] = await Promise.all([
        axios.get('/api/triage/health'),
        axios.get('/api/triage/documents'),
      ]);
      setStatus(h.data);
      setDocs(d.data.documents || []);
    } catch (err) {
      // seed endpoint may also initialize docs
      try {
        await axios.post('/api/triage/seed');
        const d = await axios.get('/api/triage/documents');
        setDocs(d.data.documents || []);
      } catch (_) {
        /* ignore */
      }
    }
  };

  useEffect(() => {
    refreshMeta();
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, busy]);

  const sendMessage = async (text) => {
    const message = (text || input || '').trim();
    if (!message || busy) return;
    setError(null);
    setInput('');
    const history = messages
      .filter((m) => m.role === 'user' || m.role === 'assistant')
      .map((m) => ({ role: m.role, content: m.content }));
    setMessages((prev) => [...prev, { role: 'user', content: message }]);
    setBusy(true);
    try {
      const { data } = await axios.post(
        '/api/triage/chat',
        { message, history },
        { timeout: 180000 },
      );
      setMessages((prev) => [
        ...prev,
        {
          role: 'assistant',
          content: data.answer || data.error || 'No answer returned.',
          citations: data.citations || [],
          verdict: data.verdict,
          tool_trace: data.tool_trace || [],
          mode: data.mode,
          degraded_mode: data.degraded_mode,
          reason: data.reason,
        },
      ]);
      if (data.degraded_mode) {
        setStatus((prev) => ({
          ...(prev || {}),
          degraded_mode: true,
          reason: data.reason || prev?.reason,
          ollama_ok: false,
        }));
      }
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

  const onUpload = async (event) => {
    const file = event.target.files?.[0];
    if (!file) return;
    setUploading(true);
    setError(null);
    try {
      const form = new FormData();
      form.append('file', file);
      await axios.post('/api/triage/upload', form, {
        headers: { 'Content-Type': 'multipart/form-data' },
        timeout: 120000,
      });
      await refreshMeta();
      setMessages((prev) => [
        ...prev,
        {
          role: 'assistant',
          content: `Indexed “${file.name}” into the RAG store. Ask questions that reference it.`,
        },
      ]);
    } catch (err) {
      setError(err.response?.data?.error || err.message);
    } finally {
      setUploading(false);
      if (fileRef.current) fileRef.current.value = '';
    }
  };

  return (
    <Box sx={{ maxWidth: 1100, mx: 'auto', mt: '5.5rem', px: 2, pb: 4 }}>
      <Typography variant="h4" sx={{ fontWeight: 600, color: '#2c3e50', mb: 0.5 }}>
        Triage Chat
      </Typography>
      <Typography variant="body1" color="text.secondary" sx={{ mb: 2 }}>
        Local agent (Ollama llama3.1) with tools over construction logs, anomaly CSVs,
        correlated sensors, and FAISS RAG on uploaded docs — including{' '}
        <code>public/chatbotpdfs</code>.
      </Typography>

      {status && (
        <Alert
          severity={status.degraded_mode || !status.ollama_ok ? 'warning' : 'success'}
          sx={{ mb: 2 }}
        >
          {status.degraded_mode || !status.ollama_ok ? (
            <>
              Degraded mode — answers may be incomplete. Reason:{' '}
              <code>{status.reason || 'ollama_unreachable'}</code>. Ollama at{' '}
              {status.ollama_base} / {status.ollama_model}
              {status.embed_model_ready === false ? ' (embed model missing)' : ''}.
            </>
          ) : (
            <>
              Ollama connected ({status.ollama_base} / {status.ollama_model}).
            </>
          )}{' '}
          Documents indexed: {(docs || []).length}.
        </Alert>
      )}
      {error && (
        <Alert severity="error" sx={{ mb: 2 }} onClose={() => setError(null)}>
          {error}
        </Alert>
      )}

      <Stack direction={{ xs: 'column', sm: 'row' }} spacing={1} sx={{ mb: 2 }} flexWrap="wrap">
        <Button
          variant="outlined"
          startIcon={uploading ? <CircularProgress size={16} /> : <UploadFileIcon />}
          onClick={() => fileRef.current?.click()}
          disabled={uploading}
        >
          Upload PDF / DOCX
        </Button>
        <input
          ref={fileRef}
          type="file"
          accept=".pdf,.docx,.txt"
          hidden
          onChange={onUpload}
        />
        {(docs || []).map((d) => (
          <Chip key={d.name} label={`${d.name} (${d.chunks} chunks)`} size="small" />
        ))}
      </Stack>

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
                {(m.verdict || m.degraded_mode) && (
                  <Typography variant="caption" display="block" sx={{ mt: 1, opacity: 0.85 }}>
                    {m.verdict ? `Verdict: ${m.verdict}` : ''}
                    {m.mode ? ` · mode=${m.mode}` : ''}
                    {m.degraded_mode ? ` · degraded (${m.reason || 'ollama_unreachable'})` : ''}
                  </Typography>
                )}
                {m.citations?.length > 0 && (
                  <Stack direction="row" spacing={0.5} sx={{ mt: 1 }} flexWrap="wrap" useFlexGap>
                    {m.citations.map((c) => (
                      <Chip key={c} label={c} size="small" variant="outlined" />
                    ))}
                  </Stack>
                )}
              </Box>
            </Box>
          ))}
          {busy && (
            <Stack direction="row" spacing={1} alignItems="center" sx={{ color: 'text.secondary' }}>
              <CircularProgress size={18} />
              <Typography variant="body2">Gathering tools…</Typography>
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
              placeholder="Ask about Strain(n), a month, or the knowledge base…"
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
