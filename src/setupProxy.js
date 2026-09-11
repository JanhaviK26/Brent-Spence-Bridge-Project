const { createProxyMiddleware } = require('http-proxy-middleware');

module.exports = function setupProxy(app) {
  // Docker production stack: nginx on :3001 serves /api → backend.
  // Dev (npm start on :3000) should proxy to :3001, NOT bare :5001 (often not exposed on host).
  const target = process.env.REACT_APP_PROXY_TARGET || 'http://127.0.0.1:3001';
  const useNginxStack = target.includes('3001');

  app.use(
    '/api',
    createProxyMiddleware({
      target,
      changeOrigin: true,
      proxyTimeout: 1800000,
      timeout: 1800000,
      pathRewrite: useNginxStack
        ? { '^/api': '/api' }
        : { '^/api': '' },
    })
  );
};
