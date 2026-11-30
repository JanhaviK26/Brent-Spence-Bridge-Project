const { createProxyMiddleware } = require('http-proxy-middleware');

module.exports = function setupProxy(app) {
  const target = process.env.REACT_APP_PROXY_TARGET || 'http://127.0.0.1:8000';
  app.use(
    '/api',
    createProxyMiddleware({
      target,
      changeOrigin: true,
      // Express strips the /api mount, so restore it for FastAPI.
      pathRewrite: { '^/': '/api/' },
      proxyTimeout: 1800000,
      timeout: 1800000,
    }),
  );
};
