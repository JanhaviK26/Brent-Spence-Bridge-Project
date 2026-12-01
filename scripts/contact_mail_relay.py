#!/usr/bin/env python3
"""Host-side contact mail relay (Docker backend has broken outbound DNS).

Listens on 127.0.0.1:5055 and the Docker bridge gateway 172.18.0.1:5055 only,
not on public interfaces. Override with CONTACT_MAIL_LISTEN (comma-separated).
POST /send JSON: firstName, lastName, email, subject, message
"""
from __future__ import annotations

import json
import os
import smtplib
import urllib.error
import urllib.request
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

TO_EMAIL = os.environ.get('CONTACT_TO_EMAIL', 'brentspenceucii@gmail.com')
SMTP_USER = os.environ.get('CONTACT_SMTP_USER', TO_EMAIL)
SMTP_PASSWORD = os.environ.get('CONTACT_SMTP_PASSWORD', '').strip()
SMTP_HOST = os.environ.get('CONTACT_SMTP_HOST', 'smtp.gmail.com')
SMTP_PORT = int(os.environ.get('CONTACT_SMTP_PORT', '587'))
LISTEN_HOSTS = [
    host.strip()
    for host in os.environ.get('CONTACT_MAIL_LISTEN', '127.0.0.1,172.18.0.1').split(',')
    if host.strip()
]
LISTEN_PORT = int(os.environ.get('CONTACT_MAIL_PORT', '5055'))
PUBLIC_ORIGIN = os.environ.get('CONTACT_PUBLIC_ORIGIN', 'https://ucii2.ceas.uc.edu')


def send_via_smtp(first_name, last_name, reply_email, subject, message):
    full_name = f'{first_name} {last_name}'.strip()
    body = (
        f'New message from the Brent Spence Bridge Contact Us form\n\n'
        f'Name: {full_name}\n'
        f'Email: {reply_email}\n'
        f'Subject: {subject}\n\n'
        f'Message:\n{message}\n'
    )
    msg = MIMEMultipart()
    msg['From'] = SMTP_USER
    msg['To'] = TO_EMAIL
    msg['Subject'] = f'[Brent Spence Contact] {subject}'
    msg['Reply-To'] = reply_email
    msg.attach(MIMEText(body, 'plain'))
    with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=30) as server:
        server.starttls()
        server.login(SMTP_USER, SMTP_PASSWORD)
        server.sendmail(SMTP_USER, [TO_EMAIL], msg.as_string())
    return 'smtp'


def send_via_formsubmit(first_name, last_name, reply_email, subject, message):
    full_name = f'{first_name} {last_name}'.strip()
    payload = json.dumps({
        'name': full_name,
        'email': reply_email,
        '_replyto': reply_email,
        'subject': f'[Brent Spence Contact] {subject}',
        'message': message,
        '_template': 'table',
        '_captcha': 'false',
    }).encode('utf-8')
    # Try public site origin first (needs one-time Activate Form), then localhost.
    origins = [
        PUBLIC_ORIGIN,
        'http://localhost:3001',
        'http://127.0.0.1:3001',
    ]
    last_err = None
    for origin in origins:
        req = urllib.request.Request(
            f'https://formsubmit.co/ajax/{TO_EMAIL}',
            data=payload,
            headers={
                'Content-Type': 'application/json',
                'Accept': 'application/json',
                'Origin': origin,
                'Referer': f'{origin}/contact',
                'User-Agent': 'Mozilla/5.0 (compatible; BrentSpenceContact/1.0)',
            },
            method='POST',
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                result = json.loads(resp.read().decode('utf-8'))
            if str(result.get('success', '')).lower() == 'true':
                return 'formsubmit'
            last_err = RuntimeError(result.get('message') or 'FormSubmit rejected the message')
            # Prefer surfacing activation errors immediately
            if 'activat' in str(last_err).lower():
                raise last_err
        except Exception as exc:
            last_err = exc
            if 'activat' in str(exc).lower():
                raise
            continue
    raise last_err or RuntimeError('FormSubmit failed')



def deliver(data):
    first_name = (data.get('firstName') or '').strip()
    last_name = (data.get('lastName') or '').strip()
    reply_email = (data.get('email') or '').strip()
    subject = (data.get('subject') or '').strip()
    message = (data.get('message') or '').strip()
    if not first_name or not reply_email or not subject or not message:
        raise ValueError('firstName, email, subject, and message are required')

    if SMTP_PASSWORD:
        return send_via_smtp(first_name, last_name, reply_email, subject, message)
    return send_via_formsubmit(first_name, last_name, reply_email, subject, message)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        print(f'[contact-mail-relay] {self.address_string()} - {fmt % args}')

    def _json(self, code, payload):
        body = json.dumps(payload).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ('/health', '/'):
            self._json(200, {'status': 'ok', 'to': TO_EMAIL, 'smtp_configured': bool(SMTP_PASSWORD)})
            return
        self._json(404, {'error': 'not found'})

    def do_POST(self):
        if self.path not in ('/send', '/contact'):
            self._json(404, {'error': 'not found'})
            return
        length = int(self.headers.get('Content-Length') or 0)
        raw = self.rfile.read(length) if length else b'{}'
        try:
            data = json.loads(raw.decode('utf-8') or '{}')
            method = deliver(data)
            self._json(200, {
                'success': True,
                'method': method,
                'to': TO_EMAIL,
                'message': f'Your message was sent to {TO_EMAIL}.',
            })
        except Exception as exc:
            msg = str(exc)
            self._json(502, {
                'success': False,
                'error': msg,
                'activation_required': 'activation' in msg.lower() or 'activate form' in msg.lower(),
            })


def main():
    import threading

    servers = []
    for host in LISTEN_HOSTS:
        try:
            servers.append(ThreadingHTTPServer((host, LISTEN_PORT), Handler))
        except OSError as exc:  # e.g. the Docker bridge is not up yet
            print(f'[contact-mail-relay] cannot listen on {host}:{LISTEN_PORT}: {exc}')
            continue
        print(f'[contact-mail-relay] listening on {host}:{LISTEN_PORT} → {TO_EMAIL}')
    if not servers:
        raise SystemExit('[contact-mail-relay] no address to listen on')
    for server in servers[1:]:
        threading.Thread(target=server.serve_forever, daemon=True).start()
    servers[0].serve_forever()


if __name__ == '__main__':
    main()
