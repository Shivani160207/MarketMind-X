from __future__ import annotations

import os
import secrets
import sys
from pathlib import Path
from typing import Callable
from flask import Flask, jsonify, render_template, request, session

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from conversation_cli import create_cli_application
from dashboard_service import DashboardService


def create_app(*, backend=None, backend_factory: Callable | None = None, testing: bool = False) -> Flask:
    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.config.update(
        SECRET_KEY=os.environ.get("FLASK_SECRET_KEY") or secrets.token_hex(32),
        MAX_CONTENT_LENGTH=16 * 1024,
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=os.environ.get("FLASK_COOKIE_SECURE", "0") == "1",
        TESTING=testing,
    )
    
    if backend is None:
        backend = (backend_factory or create_cli_application)()
    app.extensions["marketmind_backend"] = backend
    comparison_service = getattr(backend, "comparison_service", None)

    dashboard = (
        DashboardService(comparison_service)
        if comparison_service is not None
        else None
    )
    app.extensions["marketmind_dashboard"] = dashboard
    if dashboard is None:
        return jsonify({
            "status": "error",
            "message": "Dashboard services are unavailable."
        }), 503

    def session_id():
        value = session.get("marketmind_session_id")
        if not isinstance(value, str) or not value:
            value = secrets.token_urlsafe(32)
            session["marketmind_session_id"] = value
        return value

    def comparison_service():
        return backend.comparison_service

    def default_cutoff():
        return dashboard.default_cutoff()

    def error(message, status=400):
        return jsonify({"status": "error", "error": message}), status

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/health")
    def health():
        return jsonify({"status": "ok", "application": "MarketMind X"})

    @app.post("/api/chat")
    def chat():
        if not request.is_json:
            return error("Content-Type must be application/json.", 415)
        payload = request.get_json(silent=True)
        question = payload.get("message") if isinstance(payload, dict) else None
        if not isinstance(question, str) or not question.strip():
            return error("Please enter a question.")
        if len(question) > 4000:
            return error("Question must be 4,000 characters or fewer.")
        try:
            result = backend.coordinator.answer(question.strip(), session_id=session_id())
            return jsonify(result.as_dict())
        except Exception:
            app.logger.exception("Conversation request failed")
            return jsonify({"status": "error", "answer": "The request could not be completed. Please try again.", "error_code": "conversation_error"}), 500

    @app.post("/api/reset")
    def reset():
        backend.coordinator.reset_session(session_id())
        return jsonify({"status": "ok", "message": "Conversation context cleared."})

    @app.get("/api/history")
    def history():
        context = backend.coordinator.memory.get_context(session_id())
        return jsonify({"history": [{"user": turn.user_message, "assistant": turn.assistant_message} for turn in context.history]})

    @app.get("/api/dashboard/meta")
    def dashboard_meta():
        return jsonify({"campaigns": sorted(comparison_service().campaign_ids), "as_of": default_cutoff(),
                        "objectives": ["cost_per_outcome", "max_confirmed_outcomes", "net_value"],
                        "dimensions": ["region", "country", "audience", "device", "os", "platform", "channel", "language", "age_band"]})

    @app.get("/api/dashboard/overview")
    def dashboard_overview():
        try:
            ids = request.args.getlist("campaign_id") or None
            return jsonify(dashboard.overview(as_of=request.args.get("as_of"), campaign_ids=ids))
        except ValueError as exc:
            return error(str(exc))
        except Exception:
            app.logger.exception("Dashboard overview failed")
            return error("Could not load dashboard overview.", 500)

    @app.get("/api/dashboard/breakdown/<dimension>")
    def dashboard_breakdown(dimension):
        try:
            ids = request.args.getlist("campaign_id") or None
            return jsonify(dashboard.breakdown(dimension, as_of=request.args.get("as_of"), campaign_ids=ids))
        except ValueError as exc:
            return error(str(exc))
        except Exception:
            app.logger.exception("Dashboard breakdown failed")
            return error("Could not load this breakdown.", 500)

    @app.get("/api/dashboard/ads")
    def dashboard_ads():
        try:
            campaign_id = request.args.get("campaign_id", "").strip()
            return jsonify({"campaign_id": campaign_id, "advertisements": dashboard.advertisements(campaign_id)})
        except ValueError as exc:
            return error(str(exc))

    @app.post("/api/dashboard/compare/campaigns")
    def compare_campaigns():
        if not request.is_json:
            return error("JSON body required.", 415)
        payload = request.get_json(silent=True) or {}
        ids = payload.get("campaign_ids")
        if not isinstance(ids, list) or not 2 <= len(ids) <= 10 or any(not isinstance(x, str) for x in ids) or len(set(ids)) != len(ids):
            return error("Select 2 to 10 unique campaigns.")
        try:
            return jsonify(comparison_service().compare_campaigns(ids, as_of=payload.get("as_of") or default_cutoff(), objective=payload.get("objective") or None))
        except (ValueError, KeyError) as exc:
            return error(str(exc))
        except Exception:
            app.logger.exception("Campaign comparison failed")
            return error("Campaign comparison failed.", 500)

    @app.post("/api/dashboard/compare/ads")
    def compare_ads():
        if not request.is_json:
            return error("JSON body required.", 415)
        payload = request.get_json(silent=True) or {}
        campaign_id, ids = payload.get("campaign_id"), payload.get("ad_ids")
        if not isinstance(campaign_id, str):
            return error("Select a campaign.")
        if not isinstance(ids, list) or len(ids) < 2 or any(not isinstance(x, str) for x in ids) or len(set(ids)) != len(ids):
            return error("Select at least two unique advertisements.")
        try:
            return jsonify(comparison_service().compare_ads(campaign_id, ids, as_of=payload.get("as_of") or default_cutoff(), objective=payload.get("objective") or None))
        except (ValueError, KeyError) as exc:
            return error(str(exc))
        except Exception:
            app.logger.exception("Advertisement comparison failed")
            return error("Advertisement comparison failed.", 500)

    return app


if __name__ == "__main__":
    application = create_app()
    try:
        application.run(host="127.0.0.1", port=int(os.environ.get("PORT", "5000")), debug=False, threaded=False)
    finally:
        backend = application.extensions.get("marketmind_backend")
        if backend is not None:
            backend.close()
