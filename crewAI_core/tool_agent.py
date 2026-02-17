from crewai.tools import BaseTool
from typing import Any
from datetime import datetime, timedelta

# --- Email Tool (send only, via Gmail SMTP) ---
class EmailTool(BaseTool):
    name: str = "email"
    description: str = (
        "Send an email. Input: a single string in the format 'to, subject, body'.\n"
        "Example: 'alice@example.com, Hello, This is the message body.'"
    )

    def _run(self, query: str) -> str:
        import os
        from dotenv import load_dotenv
        import requests
        import smtplib
        from email.mime.text import MIMEText

        load_dotenv()
        # Debug: Print the raw input received
        print(f"[EmailTool._run] Received input: {query}")
        # Parse input string
        parts = [p.strip() for p in query.split(",", 2)]
        if len(parts) != 3:
            return {
                "agent": "tool",
                "status": "error",
                "result": "Invalid input. Format: 'to, subject, body'",
                "details": {}
            }
        to_email, subject, body = parts
        # Allow a fixed receiver for internal/testing
        receiver_override = os.getenv("GMAIL_RECEIVER_EMAIL")
        if to_email.lower() in ["test_receiver", "receiver", "", None] and receiver_override:
            to_email = receiver_override
        # Debug: Show the final recipient
        print(f"[EmailTool._run] Final recipient: {to_email}")
        from_email = os.getenv("GMAIL_FROM_EMAIL")
        gmail_app_password = os.getenv("GMAIL_APP_PASSWORD")
        if not from_email or not gmail_app_password:
            return {
                "agent": "tool",
                "status": "error",
                "result": "Please set GMAIL_FROM_EMAIL and GMAIL_APP_PASSWORD in your .env file.",
                "details": {}
            }
        try:
            msg = MIMEText(body)
            msg["Subject"] = subject
            msg["From"] = from_email
            msg["To"] = to_email
            with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
                server.login(from_email, gmail_app_password)
                server.sendmail(from_email, [to_email], msg.as_string())
            return {
                "agent": "tool",
                "status": "success",
                "result": f"Email sent to {to_email}",
                "details": {"to": to_email, "subject": subject}
            }
        except Exception as e:
            return {
                "agent": "tool",
                "status": "error",
                "result": f"Failed to send email: {e}",
                "details": {}
            }

from crewai import Agent

class DummyLLM:
    def call(self, *args, **kwargs):
        return "No LLM used."

tool_agent = Agent(
    role="Email Agent",
    goal="Send emails for the user",
    backstory="I am responsible solely for sending emails on behalf of the user.",
    tools=[EmailTool()],
    verbose=True,
    llm=DummyLLM(),
    allow_llm=False
)

