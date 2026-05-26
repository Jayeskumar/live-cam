"""
Alert dispatcher.

Fans out detection events to one or more sinks:
    * stdout (always)
    * append-only JSON-lines file (alerts.log)
    * webhook POST (configure via WEBHOOK_URL env var; works with Slack/Teams/Discord/Zapier)
    * SMS through Twilio (TWILIO_SID, TWILIO_TOKEN, TWILIO_FROM, TWILIO_TO env vars)
    * SMTP email (SMTP_HOST, SMTP_PORT, SMTP_USER, SMTP_PASS, ALERT_TO env vars)

Per-(camera, kind, subject) cooldown prevents alert flooding.

Usage:
    from alert_dispatcher import AlertDispatcher
    d = AlertDispatcher.from_env()
    d.dispatch({"camera": "front-door", "kind": "weapon", ...})
"""
from __future__ import annotations

import json
import os
import smtplib
import ssl
import time
from email.message import EmailMessage
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

try:
    from twilio.rest import Client as TwilioClient
except ImportError:  # pragma: no cover
    TwilioClient = None


class AlertDispatcher:
    def __init__(
        self,
        log_file: str | Path = "alerts.log",
        webhook_url: str | None = None,
        twilio: dict[str, str] | None = None,
        smtp: dict[str, str] | None = None,
        cooldown_seconds: float = 30.0,
    ) -> None:
        self.log_file = Path(log_file)
        self.webhook_url = webhook_url
        self.twilio_cfg = twilio
        self.smtp_cfg = smtp
        self.cooldown = cooldown_seconds
        self._last: dict[tuple[str, str, str | None], float] = {}
        self._twilio_client = (
            TwilioClient(twilio["sid"], twilio["token"]) if twilio and TwilioClient else None
        )

    @classmethod
    def from_env(cls) -> "AlertDispatcher":
        load_dotenv()
        twilio = None
        if all(os.getenv(k) for k in ("TWILIO_SID", "TWILIO_TOKEN", "TWILIO_FROM", "TWILIO_TO")):
            twilio = {
                "sid": os.environ["TWILIO_SID"], "token": os.environ["TWILIO_TOKEN"],
                "from": os.environ["TWILIO_FROM"], "to": os.environ["TWILIO_TO"],
            }
        smtp = None
        if all(os.getenv(k) for k in ("SMTP_HOST", "SMTP_USER", "SMTP_PASS", "ALERT_TO")):
            smtp = {
                "host": os.environ["SMTP_HOST"], "port": os.environ.get("SMTP_PORT", "587"),
                "user": os.environ["SMTP_USER"], "pass": os.environ["SMTP_PASS"],
                "to": os.environ["ALERT_TO"],
            }
        return cls(
            log_file=os.environ.get("ALERT_LOG", "alerts.log"),
            webhook_url=os.environ.get("WEBHOOK_URL"),
            twilio=twilio,
            smtp=smtp,
            cooldown_seconds=float(os.environ.get("ALERT_COOLDOWN", "30")),
        )

    def dispatch(self, event: dict[str, Any]) -> None:
        key = (event.get("camera", "-"), event.get("kind", "-"), event.get("subject"))
        now = time.time()
        if (last := self._last.get(key)) is not None and now - last < self.cooldown:
            return
        self._last[key] = now
        self._write_log(event)
        if self.webhook_url:
            self._post_webhook(event)
        if self.twilio_cfg:
            self._send_sms(event)
        if self.smtp_cfg:
            self._send_email(event)

    def _write_log(self, event: dict[str, Any]) -> None:
        line = json.dumps(event, default=str)
        with self.log_file.open("a") as f:
            f.write(line + "\n")

    def _post_webhook(self, event: dict[str, Any]) -> None:
        try:
            requests.post(self.webhook_url, json=event, timeout=5)
        except Exception as e:  # noqa: BLE001
            print(f"webhook failed: {e}")

    def _send_sms(self, event: dict[str, Any]) -> None:
        if not self._twilio_client:
            return
        body = self._format_human(event)
        try:
            self._twilio_client.messages.create(
                body=body, from_=self.twilio_cfg["from"], to=self.twilio_cfg["to"]
            )
        except Exception as e:  # noqa: BLE001
            print(f"sms failed: {e}")

    def _send_email(self, event: dict[str, Any]) -> None:
        msg = EmailMessage()
        msg["Subject"] = f"[SentryEye] {event.get('kind', '?').upper()} on {event.get('camera', '?')}"
        msg["From"] = self.smtp_cfg["user"]
        msg["To"] = self.smtp_cfg["to"]
        msg.set_content(self._format_human(event))
        try:
            with smtplib.SMTP(self.smtp_cfg["host"], int(self.smtp_cfg["port"])) as s:
                s.starttls(context=ssl.create_default_context())
                s.login(self.smtp_cfg["user"], self.smtp_cfg["pass"])
                s.send_message(msg)
        except Exception as e:  # noqa: BLE001
            print(f"email failed: {e}")

    def _format_human(self, event: dict[str, Any]) -> str:
        parts = [
            f"Camera: {event.get('camera', '-')}",
            f"Kind:   {event.get('kind', '-')}",
            f"Score:  {event.get('score', '-'):.2f}" if isinstance(event.get("score"), (int, float)) else "Score: -",
            f"Detail: {event.get('detail', '-')}",
            f"When:   {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(event.get('ts', time.time())))}",
        ]
        if event.get("subject"):
            parts.insert(2, f"Subject: {event['subject']}")
        return "\n".join(parts)
