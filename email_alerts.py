import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import threading
import time


class EmailAlertSystem:

    def __init__(self, sender_email, sender_password, receiver_email):

        self.sender_email = sender_email
        self.sender_password = sender_password
        self.receiver_email = receiver_email

        self.last_sent = {}
        self.cooldown = 60   # seconds


    def send_alert(self, alert_type, details):

        current_time = time.time()

        # Prevent spam emails
        if alert_type in self.last_sent:
            if current_time - self.last_sent[alert_type] < self.cooldown:
                print("⏳ Cooldown active — email not sent")
                return

        self.last_sent[alert_type] = current_time

        # Send in background thread
        threading.Thread(
            target=self._send_email,
            args=(alert_type, details),
            daemon=True
        ).start()


    def _send_email(self, alert_type, details):

        try:
            timestamp = details.get("timestamp")
            if not timestamp or timestamp == "N/A":
                timestamp = time.strftime("%Y-%m-%d %H:%M:%S")

            subject = f"🚨 {alert_type} ALERT — Smart Safety System"

            body = f"""
ALERT TYPE: {alert_type}

Location: {details.get("location", "Nirmala College, Muvattuppuzha")}
Details: {details.get("details", "Attention is needed, ASAP!")}
Time: {timestamp}

This is an automated message from Smart Safety System.
"""

            msg = MIMEMultipart()
            msg["From"] = self.sender_email
            msg["To"] = self.receiver_email
            msg["Subject"] = subject

            msg.attach(MIMEText(body, "plain"))

            print("📡 Connecting to Gmail SMTP...")

            server = smtplib.SMTP("smtp.gmail.com", 587)
            server.starttls()

            print("🔐 Logging in...")

            server.login(self.sender_email, self.sender_password)

            print("📧 Sending email...")

            server.send_message(msg)
            server.quit()

            print("✅ Email sent successfully!")

        except Exception as e:
            print("❌ Email failed:", e)
