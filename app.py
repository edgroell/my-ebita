"""
My EBITA* - An AI Financial Sidekick
*EBITA: Earnings Beat Indicator & Text Analyzer
by Ed Groell
Latest: 03-DEC-2026
"""

import os
from flask import Flask, render_template, Response, request, jsonify, redirect, url_for, flash
from flask_login import (  # pyright: ignore[reportMissingImports]
    LoginManager,
    login_user,
    logout_user,
    login_required,
    current_user,
)
from flask_limiter import Limiter  # pyright: ignore[reportMissingImports]
from flask_limiter.util import get_remote_address  # pyright: ignore[reportMissingImports]
from datetime import datetime, timezone, timedelta
from typing import Any
import logging
from logging.handlers import RotatingFileHandler
from functools import wraps
from flask_swagger_ui import get_swaggerui_blueprint
from sqlalchemy import inspect, text  # pyright: ignore[reportMissingImports]
from werkzeug.utils import secure_filename

# Importing database and data manager
from data.data_models import (
    db,
    AnalysisReport,
    ChatConversation,
    ChatMessage,
    DashboardChatConversation,
    DashboardChatMessage,
    EarningsCallTranscript,
    User,
)
from data.data_manager import DataManager

# Import AI components
from services_ai.rag_manager import RAGManager
from services_ai.vector_store import ChromaVectorStore
from services_ai.agentic_bot import AgenticBot

# Import API services
from services_api.alphavantage_service import AlphaVantageService
from services_api.mistral_service import MistralService

from dotenv import load_dotenv  # pyright: ignore[reportMissingImports]

# --- Load environment variables ---
load_dotenv()

# --- Flask App Initialization ---
app = Flask(__name__)

# --- Flask Configuration ---
app.config['SECRET_KEY'] = os.environ.get('FLASK_SECRET_KEY', 'dev-secret-key-change-in-production')
basedir = os.path.abspath(os.path.dirname(__file__))

# Session configuration for auto-logout
app.config['PERMANENT_SESSION_LIFETIME'] = timedelta(hours=1)  # Auto-logout after 1 hour of inactivity
app.config['SESSION_COOKIE_SECURE'] = not app.debug  # HTTPS only in production
app.config['SESSION_COOKIE_HTTPONLY'] = True  # Prevent JavaScript access
app.config['SESSION_COOKIE_SAMESITE'] = 'Lax'  # CSRF protection

# Ensure database directory exists
db_dir = os.path.join(basedir, 'data', 'transcripts_db')
os.makedirs(db_dir, exist_ok=True)

app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///' + os.path.join(db_dir, 'transcripts.sqlite3')
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

# --- Logging Configuration ---
if not app.debug:
    # Create logs directory
    log_dir = os.path.join(basedir, 'logs')
    os.makedirs(log_dir, exist_ok=True)
    
    # Setup file handler with rotation
    file_handler = RotatingFileHandler(
        os.path.join(log_dir, 'ebita.log'),
        maxBytes=10240000,  # 10MB
        backupCount=10
    )
    file_handler.setFormatter(logging.Formatter(
        '[%(asctime)s] %(levelname)s in %(module)s: %(message)s'
    ))
    file_handler.setLevel(logging.INFO)
    app.logger.addHandler(file_handler)
    
    app.logger.setLevel(logging.INFO)
    app.logger.info('EBITA startup')
else:
    # Console logging in debug mode
    app.logger.setLevel(logging.DEBUG)
    app.logger.info('EBITA startup (DEBUG mode)')

# Initialize extensions
db.init_app(app)

login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login' #type: ignore
login_manager.login_message = "Please log in to access this page." #type: ignore

# --- Rate Limiting Configuration ---
limiter = Limiter(
    app=app,
    key_func=get_remote_address,
    default_limits=["200 per day", "50 per hour"],
    storage_uri="memory://",
    strategy="fixed-window"
)

# --- Initialize Core Services ---
data_manager = DataManager(db)

# Initialize API Services
ALPHA_VANTAGE_API_KEY = os.environ.get("ALPHA_VANTAGE_API_KEY")
MISTRAL_API_KEY = os.environ.get("MISTRAL_API_KEY")

# Initialize other services
alphavantage_service = (
    AlphaVantageService(api_key=ALPHA_VANTAGE_API_KEY)
    if ALPHA_VANTAGE_API_KEY
    else None
)
mistral_service = MistralService(api_key=MISTRAL_API_KEY) if MISTRAL_API_KEY else None

# Initialize Vector Store and RAG Manager
vector_store = None
rag_manager = None
try:
    vector_store = ChromaVectorStore(api_key=MISTRAL_API_KEY)
    rag_manager = RAGManager(
        vector_store=vector_store,
        mistral_service=mistral_service,
    )
    app.logger.info("RAG Manager initialized successfully")
except Exception as e:
    app.logger.error(f"Failed to initialize RAG Manager: {e}")

# --- Flask-Login User Loader ---
@login_manager.user_loader
def load_user(user_id):
    return data_manager.get_user_by_id(int(user_id))

# --- Context Processor ---
@app.context_processor
def inject_global_variables():
    return dict(
        datetime=datetime,
        current_user=current_user,
        data_manager=data_manager,
        rag_enabled=rag_manager is not None
    )

# --- Helper Functions ---
def _extract_transcript_text(transcript_raw: Any) -> str:
    """Extract text from transcript_raw"""
    if transcript_raw is None:
        return ""
    if isinstance(transcript_raw, str):
        return transcript_raw
    if isinstance(transcript_raw, dict):
        return str(transcript_raw.get("text") or transcript_raw.get("transcript") or "")
    return str(transcript_raw)

def _next_fiscal_period(transcripts: list[EarningsCallTranscript]) -> tuple[int, int]:
    """Return the fiscal quarter immediately after a user's latest saved transcript."""
    latest = max(
        transcripts,
        key=lambda transcript: (transcript.fiscal_year, transcript.fiscal_quarter),
    )
    if latest.fiscal_quarter == 4:
        return latest.fiscal_year + 1, 1
    return latest.fiscal_year, latest.fiscal_quarter + 1

def _generate_analysis_report(
    transcript: EarningsCallTranscript, user_id: int
) -> tuple[AnalysisReport | None, str | None]:
    """Generate and save a report for a transcript owned by the requesting user."""
    if transcript.user_id != user_id:
        return None, "You do not have permission to analyze this transcript."
    if not mistral_service:
        return None, "Mistral analysis is unavailable. Configure MISTRAL_API_KEY and try again."

    transcript_text = _extract_transcript_text(transcript.transcript_raw)
    if not transcript_text:
        return None, "The transcript does not contain any text to analyze."

    try:
        result = mistral_service.analyze_transcript(transcript_text)
        analysis_json = result.model_dump()
    except Exception as error:
        app.logger.error(
            f"Mistral analysis failed for transcript {transcript.transcript_id}: {error}",
            exc_info=True,
        )
        return None, "Mistral analysis failed. Please try again later."

    report = data_manager.create_analysis_report(
        user_id=user_id,
        transcript_id=transcript.transcript_id,
        mistral_analysis_json=analysis_json,
    )
    if not report:
        app.logger.error(
            f"Failed to save analysis report for transcript {transcript.transcript_id}"
        )
        return None, "The transcript was saved, but its analysis report could not be saved."
    return report, None

def _index_transcript_to_rag(transcript: EarningsCallTranscript) -> bool:
    """Index a transcript into the RAG system with proper metadata"""
    if not rag_manager:
        return False
    
    try:
        transcript_text = _extract_transcript_text(transcript.transcript_raw)
        if not transcript_text:
            app.logger.warning(f"Empty transcript text for ID {transcript.transcript_id}")
            return False
        
        metadata = {
            "ticker_symbol": transcript.ticker_symbol,
            "fiscal_year": transcript.fiscal_year,
            "fiscal_quarter": transcript.fiscal_quarter,
        }
        if transcript.call_date:
            metadata["call_date"] = transcript.call_date.isoformat()
        
        rag_manager.add_texts(
            texts=[transcript_text],
            transcript_id=transcript.transcript_id,
            base_metadata=metadata
        )
        
        app.logger.info(f"Indexed transcript {transcript.transcript_id} to RAG")
        return True
        
    except Exception as e:
        app.logger.error(f"Failed to index transcript {transcript.transcript_id}: {e}")
        return False

@app.route('/api/v1/status')
@limiter.limit("30 per minute")
def status():
    """API status endpoint"""
    app.logger.debug("Status check requested")
    return jsonify({
        "status": "ok",
        "message": "EBITA API is operational",
        "services": {
            "alphavantage": alphavantage_service is not None,
            "mistral": mistral_service is not None,
            "rag": rag_manager is not None
        },
        "timestamp": datetime.now(timezone.utc).isoformat()
    }), 200

# -----------------------------------------------------
# Authentication
# -----------------------------------------------------

@app.route('/')
@limiter.limit("100 per minute")
def index():
    return render_template('index.html')

def _read_body():
    # Prefer form data; fallback to JSON
    if request.form:
        return {k: v for k, v in request.form.items()}
    return (request.get_json(silent=True) or {})

@app.route('/register', methods=['GET', 'POST'])
@limiter.limit("5 per hour")
def register():
    if request.method == 'POST':
        data = _read_body()
        username = (data.get('username') or '').strip()
        email = (data.get('email') or '').strip()
        password = (data.get('password') or '').strip()

        app.logger.info(f"Registration attempt for username: {username}, email: {email}")

        if not username or not email or not password:
            app.logger.warning(f"Registration failed: Missing fields for {username}")
            flash('All fields are required.', 'danger')
            return render_template('register.html')

        if not User.validate_username_format(username):
            app.logger.warning(f"Registration failed: Invalid username format: {username}")
            flash('Username must be 2+ chars; only letters, numbers, underscores, and hyphens.', 'danger')
            return render_template('register.html')

        if data_manager.get_user_by_username(username):
            app.logger.warning(f"Registration failed: Username already exists: {username}")
            flash('Username already exists.', 'danger')
            return render_template('register.html')

        if data_manager.get_user_by_email(email):
            app.logger.warning(f"Registration failed: Email already exists: {email}")
            flash('Email already exists.', 'danger')
            return render_template('register.html')

        user = data_manager.create_user(username, email, password)
        if user:
            app.logger.info(f"User registered successfully: {username} (ID: {user.user_id})")
            flash('Registration successful! Please log in.', 'success')
            return redirect(url_for('login'))
        else:
            app.logger.error(f"Registration failed: Could not create user {username}")
            flash('Registration failed.', 'danger')
    
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
@limiter.limit("10 per hour")
def login():
    if request.method == 'POST':
        data = _read_body()
        username = (data.get('username') or data.get('username_or_email') or '').strip()
        password = (data.get('password') or '').strip()
        remember_me = str(data.get('remember_me', False)).strip().lower() in {'1', 'true', 'on', 'yes'}

        app.logger.info(f"Login attempt for username: {username}")

        if not username or not password:
            app.logger.warning(f"Login failed: Missing credentials for {username}")
            flash('Username and password are required.', 'danger')
            return render_template('login.html')

        user = data_manager.get_user_by_username(username)
        if user and user.check_password(password):
            # Set session as permanent if remember_me is checked
            login_user(user, remember=remember_me)
            
            # Mark session as permanent to enable timeout
            from flask import session
            if remember_me:
                session.permanent = True
                app.config['PERMANENT_SESSION_LIFETIME'] = timedelta(days=30)  # 30 days if "remember me"
            else:
                session.permanent = True
                app.config['PERMANENT_SESSION_LIFETIME'] = timedelta(hours=2)  # 2 hours otherwise
            
            app.logger.info(f"User logged in successfully: {username} (ID: {user.user_id})")
            flash(f'Welcome back, {user.username}!', 'success')
            return redirect(url_for('dashboard'))
        else:
            app.logger.warning(f"Login failed: Invalid credentials for {username}")
            flash('Invalid credentials.', 'danger')
    
    return render_template('login.html')

@app.route('/logout')
@login_required
@limiter.limit("20 per hour")
def logout():
    username = current_user.username
    logout_user()
    app.logger.info(f"User logged out: {username}")
    flash('You have been logged out.', 'info')
    return redirect(url_for('index'))

@app.route('/profile', methods=['GET', 'POST'])
@login_required
@limiter.limit("10 per hour", methods=["POST"])
def profile():
    """User profile page for updating account information"""
    if request.method == 'POST':
        data = _read_body()
        username = (data.get('username') or '').strip()
        email = (data.get('email') or '').strip()
        current_password = (data.get('current_password') or '').strip()
        new_password = (data.get('new_password') or '').strip()
        confirm_password = (data.get('confirm_password') or '').strip()
        
        app.logger.info(f"Profile update attempt for user: {current_user.username} (ID: {current_user.user_id})")
        
        # Verify current password first
        if not current_user.check_password(current_password):
            app.logger.warning(f"Profile update failed: Incorrect password for {current_user.username}")
            flash('Current password is incorrect.', 'danger')
            return render_template('profile.html')
        
        # Update username if changed
        if username and username != current_user.username:
            if not User.validate_username_format(username):
                app.logger.warning(f"Profile update failed: Invalid username format: {username}")
                flash('Username must be 2+ chars; only letters, numbers, underscores, and hyphens.', 'danger')
                return render_template('profile.html')
            
            if data_manager.get_user_by_username(username):
                app.logger.warning(f"Profile update failed: Username already taken: {username}")
                flash('Username already taken.', 'danger')
                return render_template('profile.html')
            
            old_username = current_user.username
            current_user.username = username
            app.logger.info(f"Username updated: {old_username} -> {username}")
        
        # Update email if changed
        if email and email != current_user.email:
            if data_manager.get_user_by_email(email):
                app.logger.warning(f"Profile update failed: Email already in use: {email}")
                flash('Email already in use.', 'danger')
                return render_template('profile.html')
            
            old_email = current_user.email
            current_user.email = email
            app.logger.info(f"Email updated for {current_user.username}: {old_email} -> {email}")
        
        # Update password if provided
        if new_password:
            if new_password != confirm_password:
                app.logger.warning(f"Profile update failed: Password mismatch for {current_user.username}")
                flash('New passwords do not match.', 'danger')
                return render_template('profile.html')
            
            if len(new_password) < 6:
                app.logger.warning(f"Profile update failed: Password too short for {current_user.username}")
                flash('New password must be at least 6 characters.', 'danger')
                return render_template('profile.html')
            
            current_user.set_password(new_password)
            app.logger.info(f"Password updated for {current_user.username}")
        
        # Save changes
        try:
            db.session.commit()
            app.logger.info(f"Profile updated successfully for {current_user.username}")
            flash('Profile updated successfully!', 'success')
            return redirect(url_for('profile'))
        except Exception as e:
            db.session.rollback()
            app.logger.error(f"Profile update failed for {current_user.username}: {e}")
            flash(f'Error updating profile: {e}', 'danger')
            return render_template('profile.html')
    
    return render_template('profile.html')

# --- Swagger UI Configuration ---
SWAGGER_URL = '/api/docs'
API_URL = '/static/swagger.yaml'

swaggerui_blueprint = get_swaggerui_blueprint(
    SWAGGER_URL,
    API_URL,
    config={
        'app_name': "My EBITA API Documentation",
        'docExpansion': 'list',
        'defaultModelsExpandDepth': 3,
    }
)

app.register_blueprint(swaggerui_blueprint, url_prefix=SWAGGER_URL)

# -----------------------------------------------------
# Dashboard
# -----------------------------------------------------

@app.route('/dashboard')
@login_required
@limiter.limit("60 per minute")
def dashboard():
    """User dashboard"""
    app.logger.debug(f"Dashboard accessed by user: {current_user.username} (ID: {current_user.user_id})")
    reports = data_manager.get_reports_for_user(current_user.user_id)
    transcripts = data_manager.get_transcripts_for_user(current_user.user_id)

    company_groups: dict[str, dict[str, Any]] = {}
    for transcript in transcripts:
        group = company_groups.setdefault(
            transcript.ticker_symbol,
            {
                "ticker_symbol": transcript.ticker_symbol,
                "company_name": (
                    transcript.company.company_name
                    if transcript.company
                    else transcript.ticker_symbol
                ),
                "transcripts": [],
            },
        )
        group["transcripts"].append(transcript)

    for group in company_groups.values():
        group["transcripts"].sort(
            key=lambda transcript: (transcript.fiscal_year, transcript.fiscal_quarter),
            reverse=True,
        )
        group["next_fiscal_year"], group["next_fiscal_quarter"] = (
            _next_fiscal_period(group["transcripts"])
        )

    latest_reports_by_transcript: dict[int, AnalysisReport] = {}
    for report in reports:
        latest_reports_by_transcript.setdefault(report.transcript_id, report)

    return render_template('dashboard.html',
                         reports=reports[:10],
                         transcripts=transcripts,
                         company_groups=list(company_groups.values()),
                         latest_reports_by_transcript=latest_reports_by_transcript)

@app.route('/api/v1/companies/search', methods=['POST'])
@login_required
@limiter.limit("10 per hour")
def search_companies():
    """Search Alpha Vantage symbols and cache the matching company names."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "A JSON request body is required."}), 400

    keywords = payload.get("keywords")
    if not isinstance(keywords, str):
        return jsonify({"error": "Search keywords are required."}), 400
    keywords = keywords.strip()
    if not 2 <= len(keywords) <= 80:
        return jsonify({"error": "Search keywords must be between 2 and 80 characters."}), 400

    cached_companies = data_manager.get_all_companies(search_query=keywords, limit=10)
    if cached_companies:
        return jsonify(
            {
                "results": [
                    {
                        "symbol": company.ticker_symbol,
                        "name": company.company_name,
                    }
                    for company in cached_companies
                ],
                "cached": True,
            }
        )

    if not alphavantage_service:
        return jsonify({"error": "Alpha Vantage service not available."}), 503

    try:
        matches = alphavantage_service.search_symbols(keywords)
    except Exception as error:
        app.logger.error(f"Alpha Vantage company search failed for {keywords!r}: {error}", exc_info=True)
        return jsonify({"error": f"Company search failed: {error}"}), 502

    try:
        cached_companies = data_manager.cache_company_search_results(matches)
    except Exception as error:
        app.logger.error(f"Failed to cache company search results for {keywords!r}: {error}", exc_info=True)
        return jsonify({"error": "Could not save company search results."}), 500

    return jsonify(
        {
            "results": [
                {
                    "symbol": company.ticker_symbol,
                    "name": company.company_name,
                }
                for company in cached_companies
            ],
            "cached": False,
        }
    )

# -----------------------------------------------------
# Transcript Acquisition (Step 2-3)
# -----------------------------------------------------

@app.route('/api/v1/acquire_transcript', methods=['POST'])
@login_required
@limiter.limit("10 per hour")
def acquire_transcript():
    """Acquire transcript and automatically index to RAG"""
    if not alphavantage_service:
        app.logger.error("Acquire transcript failed: Alpha Vantage service not available")
        return jsonify({"error": "Alpha Vantage service not available"}), 503
    
    ticker = request.form.get('ticker', '').strip().upper()
    year = request.form.get('year', type=int)
    quarter = request.form.get('quarter', type=int)
    
    app.logger.info(f"Transcript acquisition requested by {current_user.username}: {ticker} Q{quarter} {year}")
    
    if not all([ticker, year, quarter]):
        app.logger.warning(f"Acquire transcript failed: Missing parameters")
        flash("Ticker, year, and quarter are required.", 'danger')
        return redirect(url_for('dashboard'))
    
    try:
        # Check if transcript exists before making any Alpha Vantage requests.
        if year is None or quarter is None:
            flash("Year and quarter are required.", 'danger')
            return redirect(url_for('dashboard'))
        existing = data_manager.get_transcript_by_details(ticker, year, quarter)
        if existing:
            app.logger.info(f"Transcript already exists: {ticker} Q{quarter} {year} (ID: {existing.transcript_id})")
            flash(f"Transcript already exists (ID: {existing.transcript_id})", 'info')
            return redirect(url_for('dashboard'))

        # Check/create company
        company = data_manager.get_company_by_ticker(ticker)
        company_profile = None
        if not company:
            try:
                company_profile = alphavantage_service.get_company_profile_basic(ticker)
            except Exception as error:
                app.logger.warning(
                    f"Could not fetch Alpha Vantage company profile for {ticker}: {error}"
                )

        if not company:
            company = data_manager.add_company(
                ticker_symbol=(company_profile or {}).get('symbol') or ticker,
                company_name=(company_profile or {}).get('name') or ticker,
                logo_url=(company_profile or {}).get('logo_url') or "",
            )
            if company:
                app.logger.info(f"Company created: {ticker}")
            else:
                app.logger.error(f"Failed to create company record for {ticker}")
                flash(f"Failed to create company record for {ticker}.", 'danger')
                return redirect(url_for('dashboard'))

        elif company.logo_url is None or (
            company.logo_url
            and not AlphaVantageService.is_valid_logo_url(company.logo_url)
        ):
            try:
                company.logo_url = alphavantage_service.get_company_logo_url(ticker)
            except Exception as error:
                company.logo_url = ""
                app.logger.warning(
                    f"Could not fetch Alpha Vantage company logo for {ticker}: {error}"
                )
            try:
                db.session.commit()
            except Exception as error:
                db.session.rollback()
                app.logger.warning(f"Could not cache company logo for {ticker}: {error}")
        
        # Fetch transcript from Alpha Vantage
        app.logger.info(f"Fetching transcript from Alpha Vantage: {ticker} Q{quarter} {year}")
        transcript_data = alphavantage_service.get_earnings_transcript(
            ticker, year, quarter
        )
        if not transcript_data:
            app.logger.warning(f"Transcript not found: {ticker} Q{quarter} {year}")
            flash(f"Transcript not found for {ticker} Q{quarter} {year}", 'danger')
            return redirect(url_for('dashboard'))
        
        transcript_date = transcript_data.get('date')
        call_date = (
            datetime.strptime(transcript_date, '%Y-%m-%d')
            if transcript_date
            else None
        )
        
        # Save transcript to database
        new_transcript = data_manager.add_transcript(
            user_id=current_user.user_id,
            ticker_symbol=ticker,
            fiscal_year=year,
            fiscal_quarter=quarter,
            call_date=call_date,
            transcript_raw=transcript_data['transcript'],
            transcript_split=transcript_data.get('transcript_split'),
            source_url=f"AlphaVantage:{ticker}-{year}-Q{quarter}"
        )
        
        if not new_transcript:
            app.logger.error(f"Failed to save transcript: {ticker} Q{quarter} {year}")
            flash("Failed to save transcript", 'danger')
            return redirect(url_for('dashboard'))
        
        app.logger.info(f"Transcript saved: {ticker} Q{quarter} {year} (ID: {new_transcript.transcript_id})")
        
        # Step 3: Auto-index to RAG
        if rag_manager:
            indexed = _index_transcript_to_rag(new_transcript)
            if indexed:
                app.logger.info(f"Transcript indexed to RAG: {new_transcript.transcript_id}")
                flash(f"✓ Transcript acquired and indexed! (ID: {new_transcript.transcript_id})", 'success')
            else:
                app.logger.warning(f"Transcript saved but indexing failed: {new_transcript.transcript_id}")
                flash(f"Transcript acquired (ID: {new_transcript.transcript_id}) but indexing failed", 'warning')
        else:
            flash(f"Transcript acquired (ID: {new_transcript.transcript_id})", 'success')
        
        return redirect(url_for('dashboard'))
        
    except Exception as e:
        app.logger.error(f"Error acquiring transcript {ticker} Q{quarter} {year}: {e}", exc_info=True)
        flash(f"Error: {e}", 'danger')
        return redirect(url_for('dashboard'))

@app.route('/companies/<ticker>/check-transcript', methods=['POST'])
@login_required
@limiter.limit("10 per hour")
def check_new_transcript(ticker: str):
    """Check a user's saved ticker for the next fiscal-quarter transcript."""
    ticker = ticker.strip().upper()
    user_transcripts = [
        transcript
        for transcript in data_manager.get_transcripts_for_user(current_user.user_id)
        if transcript.ticker_symbol.upper() == ticker
    ]
    if not user_transcripts:
        app.logger.warning(
            f"Transcript check requested for untracked ticker {ticker} "
            f"by {current_user.username}"
        )
        flash("That ticker is not in your saved transcripts.", "danger")
        return redirect(url_for("dashboard"))

    if not alphavantage_service:
        app.logger.error("Transcript check failed: Alpha Vantage service not available")
        flash("Alpha Vantage is unavailable. Please try again later.", "danger")
        return redirect(url_for("dashboard"))

    fiscal_year, fiscal_quarter = _next_fiscal_period(user_transcripts)
    app.logger.info(
        f"Checking for {ticker} Q{fiscal_quarter} {fiscal_year} transcript "
        f"for {current_user.username}"
    )

    try:
        transcript_data = alphavantage_service.get_earnings_transcript(
            ticker, fiscal_year, fiscal_quarter
        )
    except Exception as error:
        app.logger.error(
            f"Alpha Vantage transcript check failed for "
            f"{ticker} Q{fiscal_quarter} {fiscal_year}: {error}",
            exc_info=True,
        )
        flash("Could not check for a new transcript. Please try again later.", "danger")
        return redirect(url_for("dashboard"))

    if not transcript_data:
        flash(
            f"No new transcript found for {ticker} Q{fiscal_quarter} "
            f"{fiscal_year} yet. This check used one Alpha Vantage request; "
            "you can check again later.",
            "info",
        )
        return redirect(url_for("dashboard"))

    transcript_date = transcript_data.get("date")
    try:
        call_date = (
            datetime.strptime(transcript_date, "%Y-%m-%d")
            if transcript_date
            else None
        )
    except (TypeError, ValueError) as error:
        app.logger.error(
            f"Invalid call date from Alpha Vantage for "
            f"{ticker} Q{fiscal_quarter} {fiscal_year}: {error}",
            exc_info=True,
        )
        flash(
            "Alpha Vantage returned a transcript with an invalid call date; "
            "it could not be saved.",
            "danger",
        )
        return redirect(url_for("dashboard"))
    transcript = data_manager.add_transcript(
        user_id=current_user.user_id,
        ticker_symbol=ticker,
        fiscal_year=fiscal_year,
        fiscal_quarter=fiscal_quarter,
        call_date=call_date,
        transcript_raw=transcript_data["transcript"],
        transcript_split=transcript_data.get("transcript_split"),
        source_url=f"AlphaVantage:{ticker}-{fiscal_year}-Q{fiscal_quarter}",
    )
    if not transcript:
        app.logger.error(
            f"Failed to save checked transcript for "
            f"{ticker} Q{fiscal_quarter} {fiscal_year}"
        )
        flash(
            f"A transcript was found for {ticker} Q{fiscal_quarter} "
            f"{fiscal_year}, but it could not be saved.",
            "danger",
        )
        return redirect(url_for("dashboard"))

    if rag_manager and not _index_transcript_to_rag(transcript):
        app.logger.warning(
            f"Transcript {transcript.transcript_id} was saved but could not be indexed"
        )

    report, analysis_error = _generate_analysis_report(
        transcript, current_user.user_id
    )
    if report:
        flash(
            f"New {ticker} Q{fiscal_quarter} {fiscal_year} transcript acquired "
            f"and analyzed. View report #{report.report_id} below.",
            "success",
        )
    else:
        flash(
            f"New {ticker} Q{fiscal_quarter} {fiscal_year} transcript acquired, "
            f"but an AI report was not generated: {analysis_error} "
            "You can retry from the transcript list.",
            "warning",
        )
    return redirect(url_for("dashboard"))

@app.route('/transcripts/<int:transcript_id>')
@login_required
@limiter.limit("30 per minute")
def view_transcript(transcript_id):
    """View transcript details"""
    app.logger.debug(f"Transcript view requested: {transcript_id} by {current_user.username}")
    transcript = data_manager.get_transcript_by_id(transcript_id)
    if not transcript:
        app.logger.warning(f"Transcript not found: {transcript_id}")
        flash("Transcript not found", 'danger')
        return redirect(url_for('dashboard'))
    
    return render_template('transcript_view.html', transcript=transcript)

@app.route('/api/v1/transcripts/<int:transcript_id>', methods=['GET'])
@login_required
@limiter.limit("30 per minute")
def get_transcript(transcript_id):
    """Get transcript data as JSON (API endpoint)"""
    app.logger.debug(f"Transcript API request: {transcript_id} by {current_user.username}")
    transcript = data_manager.get_transcript_by_id(transcript_id)
    if not transcript:
        app.logger.warning(f"Transcript not found: {transcript_id}")
        return jsonify({"error": "Transcript not found"}), 404
    
    return jsonify({
        "transcript_id": transcript.transcript_id,
        "ticker_symbol": transcript.ticker_symbol,
        "fiscal_year": transcript.fiscal_year,
        "fiscal_quarter": transcript.fiscal_quarter,
        "call_date": transcript.call_date.isoformat() if transcript.call_date else None,
        "transcript_raw": _extract_transcript_text(transcript.transcript_raw),
        "source_url": transcript.source_url
    }), 200

@app.route('/api/v1/transcripts/<int:transcript_id>/delete', methods=['POST'])
@login_required
@limiter.limit("10 per hour")
def delete_transcript(transcript_id):
    """Delete a transcript and its reports"""
    app.logger.info(f"Transcript deletion requested: {transcript_id} by {current_user.username}")
    transcript = data_manager.get_transcript_by_id(transcript_id)
    if not transcript:
        app.logger.warning(f"Transcript not found for deletion: {transcript_id}")
        flash("Transcript not found", 'danger')
        return redirect(url_for('dashboard'))
    
    if transcript.user_id != current_user.user_id:
        app.logger.warning(f"Unauthorized transcript deletion attempt: {transcript_id} by {current_user.username}")
        flash("Unauthorized", 'danger')
        return redirect(url_for('dashboard'))
    
    try:
        data_manager.delete_transcript(transcript_id)
        app.logger.info(f"Transcript deleted: {transcript_id}")
        flash(f"Transcript {transcript_id} deleted successfully", 'success')
    except Exception as e:
        app.logger.error(f"Error deleting transcript {transcript_id}: {e}")
        flash(f"Error deleting transcript: {e}", 'danger')
    
    return redirect(url_for('dashboard'))

@app.route('/api/v1/reports/<int:report_id>/delete', methods=['POST'])
@login_required
@limiter.limit("10 per hour")
def delete_analysis_report(report_id):
    """Delete an analysis report"""
    app.logger.info(f"Report deletion requested: {report_id} by {current_user.username}")
    report = data_manager.get_report_by_id(report_id)
    if not report:
        app.logger.warning(f"Report not found for deletion: {report_id}")
        flash("Report not found", 'danger')
        return redirect(url_for('dashboard'))
    
    if report.user_id != current_user.user_id:
        app.logger.warning(f"Unauthorized report deletion attempt: {report_id} by {current_user.username}")
        flash("Unauthorized", 'danger')
        return redirect(url_for('dashboard'))
    
    try:
        data_manager.delete_analysis_report(report_id)
        app.logger.info(f"Report deleted: {report_id}")
        flash(f"Report {report_id} deleted successfully", 'success')
    except Exception as e:
        app.logger.error(f"Error deleting report {report_id}: {e}")
        flash(f"Error deleting report: {e}", 'danger')
    
    return redirect(url_for('dashboard'))

# -----------------------------------------------------
# AI Analysis (Step 4)
# -----------------------------------------------------

@app.route('/api/v1/analysis', methods=['POST'])
@login_required
@limiter.limit("5 per hour")
def request_analysis():
    """Run AI analysis on transcript using Mistral."""
    transcript_id = request.form.get('transcript_id', type=int)
    
    app.logger.info(f"AI analysis requested for transcript {transcript_id} by {current_user.username}")
    
    if not transcript_id:
        app.logger.warning("Analysis request missing transcript_id")
        flash("Transcript ID is required.", 'danger')
        return redirect(url_for('dashboard'))
    
    transcript = data_manager.get_transcript_by_id(transcript_id)
    if not transcript:
        app.logger.warning(f"Transcript not found for analysis: {transcript_id}")
        flash("Transcript not found", 'danger')
        return redirect(url_for('dashboard'))

    if transcript.user_id != current_user.user_id:
        app.logger.warning(
            f"Unauthorized analysis attempt: transcript {transcript_id} "
            f"requested by {current_user.username}"
        )
        flash("Transcript not found", "danger")
        return redirect(url_for('dashboard'))

    app.logger.info(f"Running Mistral analysis for transcript {transcript_id}")
    new_report, analysis_error = _generate_analysis_report(
        transcript, current_user.user_id
    )

    if new_report:
        app.logger.info(f"Analysis report created: {new_report.report_id} for transcript {transcript_id}")
        flash(f"✓ Analysis complete! Report #{new_report.report_id} created.", 'success')
        return redirect(url_for('dashboard'))
    else:
        flash(analysis_error or "Failed to save analysis report", 'danger')
        return redirect(url_for('dashboard'))

@app.route('/analysis/<int:report_id>')
@login_required
@limiter.limit("30 per minute")
def view_analysis_report(report_id):
    """View analysis report (Step 4 - display results)"""
    app.logger.debug(f"Analysis report view requested: {report_id} by {current_user.username}")
    report = data_manager.get_report_by_id(report_id)
    
    if not report:
        app.logger.warning(f"Report not found: {report_id}")
        flash("Report not found", 'danger')
        return redirect(url_for('dashboard'))
    
    if report.user_id != current_user.user_id:
        app.logger.warning(f"Unauthorized report access attempt: {report_id} by {current_user.username}")
        flash("Unauthorized", 'danger')
        return redirect(url_for('dashboard'))
    
    company = report.transcript.company
    if company and alphavantage_service and (
        company.logo_url is None
        or (
            company.logo_url
            and not AlphaVantageService.is_valid_logo_url(company.logo_url)
        )
    ):
        try:
            company.logo_url = alphavantage_service.get_company_logo_url(
                company.ticker_symbol
            )
        except Exception as error:
            app.logger.warning(
                f"Could not refresh company logo for {company.ticker_symbol}: {error}"
            )
            company.logo_url = ""

        try:
            db.session.commit()
        except Exception as error:
            db.session.rollback()
            app.logger.warning(
                f"Could not save company logo for {company.ticker_symbol}: {error}"
            )

    return render_template('analysis_report.html', report=report)

@app.route('/api/v1/reports/<int:report_id>/raw/<ai_name>')
@login_required
@limiter.limit("30 per minute")
def view_raw_analysis_json(report_id, ai_name):
    """View raw JSON data for a specific AI service's analysis"""
    app.logger.debug(f"Raw JSON requested: report {report_id}, AI {ai_name} by {current_user.username}")
    report = data_manager.get_report_by_id(report_id)
    
    if not report:
        app.logger.warning(f"Report not found for raw JSON: {report_id}")
        return jsonify({"error": "Report not found"}), 404
    
    if report.user_id != current_user.user_id:
        app.logger.warning(f"Unauthorized raw JSON access: report {report_id} by {current_user.username}")
        return jsonify({"error": "Unauthorized"}), 403
    
    if ai_name != 'mistral':
        app.logger.warning(f"Invalid AI service name requested: {ai_name}")
        return jsonify({"error": "Invalid AI service name"}), 400
    raw_data = report.mistral_analysis_json
    
    return jsonify(raw_data), 200, {'Content-Type': 'application/json'}

@app.route('/api/v1/reports/<int:report_id>/download')
@login_required
@limiter.limit("20 per hour")
def download_analysis_report(report_id):
    """Download analysis report as JSON"""
    app.logger.info(f"JSON download requested: report {report_id} by {current_user.username}")
    report = data_manager.get_report_by_id(report_id)
    
    if not report:
        app.logger.warning(f"Report not found for download: {report_id}")
        flash('Report not found.', 'danger')
        return redirect(url_for('dashboard'))
    
    if report.user_id != current_user.user_id:
        app.logger.warning(f"Unauthorized download attempt: report {report_id} by {current_user.username}")
        flash('Unauthorized access.', 'danger')
        return redirect(url_for('dashboard'))
    
    mistral_analysis = report.mistral_analysis_json or {}
    structured_output = mistral_analysis.get('structured_output', {})
    key_metrics = structured_output.get('key_metrics', {})

    # Prepare report data for download
    report_data = {
        'report_id': report.report_id,
        'company': {
            'name': report.transcript.company.company_name if report.transcript.company else report.transcript.ticker_symbol,
            'ticker': report.transcript.ticker_symbol,
            'logo_url': report.transcript.company.logo_url if report.transcript.company else None
        },
        'transcript': {
            'fiscal_year': report.transcript.fiscal_year,
            'fiscal_quarter': report.transcript.fiscal_quarter,
            'call_date': report.transcript.call_date.isoformat() if report.transcript.call_date else None,
        },
        'analysis_date': report.analysis_date.isoformat() if report.analysis_date else None,
        'mistral': {
            'summary': structured_output.get('summary'),
            'concise_rationale': structured_output.get('concise_rationale'),
            'overall_sentiment': structured_output.get('overall_sentiment'),
            'management_confidence_score': key_metrics.get('management_confidence_score'),
            'evasiveness_score_q_a': key_metrics.get('evasiveness_score_q_a'),
            'key_topics_discussed': structured_output.get('key_topics', []),
            'red_flags_identified': structured_output.get('red_flags', []),
            'request_ms': mistral_analysis.get('request_time_ms'),
        }
    }
    
    # Create filename
    company_name = report.transcript.company.company_name if report.transcript.company else report.transcript.ticker_symbol
    filename = f"{company_name.replace(' ', '_')}_Q{report.transcript.fiscal_quarter}_{report.transcript.fiscal_year}_Analysis.json"
    
    app.logger.info(f"JSON downloaded: report {report_id} by {current_user.username}")
    
    # Return as downloadable JSON
    response = jsonify(report_data)
    response.headers['Content-Disposition'] = f'attachment; filename={filename}'
    response.headers['Content-Type'] = 'application/json'
    
    return response

# -----------------------------------------------------
# Persistent Chat Conversations
# -----------------------------------------------------

def _get_owned_chat_conversation(conversation_id: int) -> ChatConversation | None:
    conversation = db.session.get(ChatConversation, conversation_id)
    if (
        conversation is None
        or conversation.analysis_report.user_id != current_user.user_id
        or conversation.analysis_report.transcript.user_id != current_user.user_id
    ):
        return None
    return conversation


def _get_owned_dashboard_chat_conversation(
    conversation_id: int,
) -> DashboardChatConversation | None:
    conversation = db.session.get(DashboardChatConversation, conversation_id)
    if conversation is None or conversation.user_id != current_user.user_id:
        return None
    return conversation


def _conversation_turns(conversation_id: int) -> list[dict[str, str]]:
    messages = (
        ChatMessage.query
        .filter_by(conversation_id=conversation_id)
        .order_by(ChatMessage.message_id.desc())
        .limit(20)
        .all()
    )
    messages.reverse()

    turns: list[dict[str, str]] = []
    pending_question: str | None = None
    for message in messages:
        if message.role == 'user':
            pending_question = message.content
        elif pending_question is not None:
            turns.append({
                'question': pending_question,
                'answer': message.content,
            })
            pending_question = None
    return turns[-6:]


def _dashboard_conversation_turns(conversation_id: int) -> list[dict[str, str]]:
    messages = (
        DashboardChatMessage.query
        .filter_by(conversation_id=conversation_id)
        .order_by(DashboardChatMessage.message_id.desc())
        .limit(20)
        .all()
    )
    messages.reverse()

    turns: list[dict[str, str]] = []
    pending_question: str | None = None
    for message in messages:
        if message.role == 'user':
            pending_question = message.content
        elif pending_question is not None:
            turns.append({
                'question': pending_question,
                'answer': message.content,
            })
            pending_question = None
    return turns[-6:]


def _create_chat_bot(conversation: ChatConversation) -> AgenticBot:
    if not rag_manager:
        raise RuntimeError(
            'RAG system not available. Please ensure vector database is initialized.'
        )
    if not mistral_service:
        raise RuntimeError('Mistral service not available; configure MISTRAL_API_KEY')

    owned_transcript_ids = [
        row[0]
        for row in EarningsCallTranscript.query.with_entities(
            EarningsCallTranscript.transcript_id
        ).filter_by(user_id=current_user.user_id).all()
    ]
    bot = AgenticBot(
        rag_manager=rag_manager,
        transcript_id=conversation.analysis_report.transcript_id,
        mistral_service=mistral_service,
        staan_api_key=os.environ.get("STAAN_API_KEY"),
        user_id=str(current_user.user_id),
        search_scope=conversation.search_scope,
        allowed_transcript_ids=owned_transcript_ids,
    )
    bot.set_conversation_history(_conversation_turns(conversation.conversation_id))
    return bot


def _create_dashboard_chat_bot(
    conversation: DashboardChatConversation,
) -> AgenticBot:
    if not rag_manager:
        raise RuntimeError(
            'RAG system not available. Please ensure vector database is initialized.'
        )
    if not mistral_service:
        raise RuntimeError('Mistral service not available; configure MISTRAL_API_KEY')

    owned_transcript_ids = [
        row[0]
        for row in EarningsCallTranscript.query.with_entities(
            EarningsCallTranscript.transcript_id
        ).filter_by(user_id=current_user.user_id).all()
    ]
    bot = AgenticBot(
        rag_manager=rag_manager,
        transcript_id=None,
        mistral_service=mistral_service,
        staan_api_key=os.environ.get("STAAN_API_KEY"),
        user_id=str(current_user.user_id),
        search_scope="my_transcripts",
        allowed_transcript_ids=owned_transcript_ids,
        always_search_all_transcripts=True,
    )
    bot.set_conversation_history(
        _dashboard_conversation_turns(conversation.conversation_id)
    )
    return bot


def _conversation_json(conversation: ChatConversation) -> dict[str, Any]:
    return {
        'conversation_id': conversation.conversation_id,
        'title': conversation.title,
        'search_scope': conversation.search_scope,
        'created_at': conversation.created_at.isoformat(),
        'updated_at': conversation.updated_at.isoformat(),
    }


def _dashboard_conversation_json(
    conversation: DashboardChatConversation,
) -> dict[str, Any]:
    return {
        'conversation_id': conversation.conversation_id,
        'title': conversation.title,
        'created_at': conversation.created_at.isoformat(),
        'updated_at': conversation.updated_at.isoformat(),
    }


def _save_user_chat_message(
    conversation: ChatConversation,
    content: str,
) -> str | None:
    has_messages = ChatMessage.query.filter_by(
        conversation_id=conversation.conversation_id,
    ).first() is not None
    provisional_title = None
    db.session.add(ChatMessage(
        conversation_id=conversation.conversation_id,
        role='user',
        content=content,
    ))
    if not has_messages and conversation.title == 'New conversation':
        title = ' '.join(content.split())
        conversation.title = title[:117].rstrip() + '...' if len(title) > 120 else title
        provisional_title = conversation.title
    conversation.updated_at = datetime.now()
    db.session.commit()
    return provisional_title


def _save_dashboard_user_chat_message(
    conversation: DashboardChatConversation,
    content: str,
) -> str | None:
    has_messages = DashboardChatMessage.query.filter_by(
        conversation_id=conversation.conversation_id,
    ).first() is not None
    provisional_title = None
    db.session.add(DashboardChatMessage(
        conversation_id=conversation.conversation_id,
        role='user',
        content=content,
    ))
    if not has_messages and conversation.title == 'New conversation':
        title = ' '.join(content.split())
        conversation.title = title[:117].rstrip() + '...' if len(title) > 120 else title
        provisional_title = conversation.title
    conversation.updated_at = datetime.now()
    db.session.commit()
    return provisional_title


def _apply_generated_chat_title(
    bot: AgenticBot,
    conversation: ChatConversation | DashboardChatConversation,
    provisional_title: str | None,
    question: str,
    answer: str,
) -> None:
    if provisional_title is None:
        return
    try:
        generated_title = bot.generate_conversation_title(question, answer)
    except Exception as error:
        app.logger.warning(
            f"Failed to generate a title for conversation {conversation.conversation_id}: {error}",
            exc_info=True,
        )
        return

    db.session.refresh(conversation)
    if conversation.title == provisional_title:
        conversation.title = generated_title


def _save_assistant_chat_message(conversation: ChatConversation, content: str) -> None:
    db.session.add(ChatMessage(
        conversation_id=conversation.conversation_id,
        role='assistant',
        content=content,
    ))
    conversation.updated_at = datetime.now()
    db.session.commit()


def _save_dashboard_assistant_chat_message(
    conversation: DashboardChatConversation,
    content: str,
) -> None:
    db.session.add(DashboardChatMessage(
        conversation_id=conversation.conversation_id,
        role='assistant',
        content=content,
    ))
    conversation.updated_at = datetime.now()
    db.session.commit()


@app.route('/api/v1/reports/<int:report_id>/chat/conversations', methods=['GET'])
@login_required
@limiter.limit("60 per minute")
def list_chat_conversations(report_id: int):
    report = AnalysisReport.query.filter_by(
        report_id=report_id,
        user_id=current_user.user_id,
    ).first()
    if not report or report.transcript.user_id != current_user.user_id:
        return jsonify({'error': 'Analysis report not found'}), 404

    conversations = (
        ChatConversation.query
        .filter_by(report_id=report_id)
        .order_by(ChatConversation.updated_at.desc(), ChatConversation.conversation_id.desc())
        .all()
    )
    return jsonify({
        'conversations': [_conversation_json(conversation) for conversation in conversations]
    })


@app.route('/api/v1/reports/<int:report_id>/chat/conversations', methods=['POST'])
@login_required
@limiter.limit("30 per hour")
def create_chat_conversation(report_id: int):
    report = AnalysisReport.query.filter_by(
        report_id=report_id,
        user_id=current_user.user_id,
    ).first()
    if not report or report.transcript.user_id != current_user.user_id:
        return jsonify({'error': 'Analysis report not found'}), 404

    conversation = ChatConversation(report_id=report.report_id)
    db.session.add(conversation)
    try:
        db.session.commit()
    except Exception as error:
        db.session.rollback()
        app.logger.error(f"Failed to create conversation for report {report_id}: {error}", exc_info=True)
        return jsonify({'error': 'Failed to create conversation'}), 500

    return jsonify({'conversation': _conversation_json(conversation)}), 201


@app.route('/api/v1/chat/conversations/<int:conversation_id>', methods=['GET'])
@login_required
@limiter.limit("60 per minute")
def get_chat_conversation(conversation_id: int):
    conversation = _get_owned_chat_conversation(conversation_id)
    if not conversation:
        return jsonify({'error': 'Conversation not found'}), 404

    messages = ChatMessage.query.filter_by(
        conversation_id=conversation_id,
    ).order_by(ChatMessage.message_id.asc()).all()
    return jsonify({
        'conversation': _conversation_json(conversation),
        'messages': [
            {
                'role': message.role,
                'content': message.content,
                'created_at': message.created_at.isoformat(),
            }
            for message in messages
        ],
    })


@app.route('/api/v1/chat/conversations/<int:conversation_id>', methods=['PATCH'])
@login_required
@limiter.limit("30 per minute")
def update_chat_conversation(conversation_id: int):
    conversation = _get_owned_chat_conversation(conversation_id)
    if not conversation:
        return jsonify({'error': 'Conversation not found'}), 404

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'error': 'A JSON request body is required'}), 400

    if not set(data).issubset({'search_scope', 'title'}):
        return jsonify({'error': 'Only title and search_scope can be updated'}), 400
    if not data:
        return jsonify({'error': 'Provide a title or search_scope to update'}), 400

    search_scope = data.get('search_scope')
    if 'search_scope' in data:
        if search_scope not in {'current_transcript', 'my_transcripts'}:
            return jsonify({
                'error': "search_scope must be 'current_transcript' or 'my_transcripts'"
            }), 400

    title = data.get('title')
    if 'title' in data:
        if not isinstance(title, str) or not title.strip() or len(title.strip()) > 120:
            return jsonify({
                'error': 'title must be a non-empty string of at most 120 characters'
            }), 400

    if 'search_scope' in data:
        conversation.search_scope = search_scope
    if 'title' in data:
        assert isinstance(title, str)
        conversation.title = title.strip()
    conversation.updated_at = datetime.now()
    try:
        db.session.commit()
    except Exception as error:
        db.session.rollback()
        app.logger.error(f"Failed to update conversation {conversation_id}: {error}", exc_info=True)
        return jsonify({'error': 'Failed to update conversation'}), 500

    return jsonify({'conversation': _conversation_json(conversation)})


@app.route('/api/v1/chat/conversations/<int:conversation_id>', methods=['DELETE'])
@login_required
@limiter.limit("30 per minute")
def delete_chat_conversation(conversation_id: int):
    conversation = _get_owned_chat_conversation(conversation_id)
    if not conversation:
        return jsonify({'error': 'Conversation not found'}), 404

    try:
        db.session.delete(conversation)
        db.session.commit()
    except Exception as error:
        db.session.rollback()
        app.logger.error(
            f"Failed to delete conversation {conversation_id}: {error}",
            exc_info=True,
        )
        return jsonify({'error': 'Failed to delete conversation'}), 500

    return jsonify({'message': 'Conversation deleted'})


@app.route('/api/v1/chat', methods=['POST'])
@login_required
@limiter.limit("20 per minute")
def chat_with_bot():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'error': 'A JSON request body is required'}), 400

    conversation_id = data.get('conversation_id')
    message = data.get('message')
    if not isinstance(conversation_id, int) or not isinstance(message, str) or not message.strip():
        return jsonify({'error': 'A conversation_id and non-empty message are required'}), 400

    conversation = _get_owned_chat_conversation(conversation_id)
    if not conversation:
        return jsonify({'error': 'Conversation not found'}), 404

    try:
        bot = _create_chat_bot(conversation)
    except RuntimeError as error:
        app.logger.error(f"Chatbot unavailable for conversation {conversation_id}: {error}")
        return jsonify({'error': str(error)}), 503
    except Exception as error:
        app.logger.error(f"Failed to initialize conversation {conversation_id}: {error}", exc_info=True)
        return jsonify({'error': 'Failed to initialize chatbot'}), 500

    user_message = message.strip()
    try:
        provisional_title = _save_user_chat_message(conversation, user_message)
    except Exception as error:
        db.session.rollback()
        app.logger.error(f"Failed to save user message for conversation {conversation_id}: {error}", exc_info=True)
        return jsonify({'error': 'Failed to save message'}), 500

    try:
        response_text = bot.invoke(user_message)
    except Exception as error:
        db.session.rollback()
        app.logger.error(f"Chat response failed for conversation {conversation_id}: {error}", exc_info=True)
        return jsonify({'error': 'Failed to generate response'}), 500

    try:
        _apply_generated_chat_title(
            bot,
            conversation,
            provisional_title,
            user_message,
            response_text,
        )
        _save_assistant_chat_message(conversation, response_text)
    except Exception as error:
        db.session.rollback()
        app.logger.error(f"Failed to save assistant response for conversation {conversation_id}: {error}", exc_info=True)
        return jsonify({'error': 'Failed to save response'}), 500

    return jsonify({
        'response': response_text,
        'conversation_id': conversation_id,
    })


@app.route('/api/v1/transcripts/<int:transcript_id>/chat/stream', methods=['POST'])
@login_required
@limiter.limit("30 per hour")
def stream_chat_with_transcript(transcript_id: int):
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'error': 'A JSON request body is required'}), 400

    conversation_id = data.get('conversation_id')
    user_message = data.get('message')
    if not isinstance(conversation_id, int) or not isinstance(user_message, str) or not user_message.strip():
        return jsonify({'error': 'A conversation_id and non-empty message are required'}), 400

    conversation = _get_owned_chat_conversation(conversation_id)
    if (
        not conversation
        or conversation.analysis_report.transcript_id != transcript_id
    ):
        return jsonify({'error': 'Conversation not found'}), 404

    try:
        bot = _create_chat_bot(conversation)
    except RuntimeError as error:
        app.logger.error(f"Chatbot unavailable for conversation {conversation_id}: {error}")
        return jsonify({'error': str(error)}), 503
    except Exception as error:
        app.logger.error(f"Failed to initialize conversation {conversation_id}: {error}", exc_info=True)
        return jsonify({'error': 'Failed to initialize chatbot'}), 500

    user_message = user_message.strip()
    try:
        provisional_title = _save_user_chat_message(conversation, user_message)
    except Exception as error:
        db.session.rollback()
        app.logger.error(f"Failed to save user message for conversation {conversation_id}: {error}", exc_info=True)
        return jsonify({'error': 'Failed to save message'}), 500

    try:
        response_text = bot.stream(user_message)
    except Exception as error:
        db.session.rollback()
        app.logger.error(f"Stream response failed for conversation {conversation_id}: {error}", exc_info=True)
        return jsonify({'error': 'Failed to generate response'}), 500

    try:
        _apply_generated_chat_title(
            bot,
            conversation,
            provisional_title,
            user_message,
            response_text,
        )
        _save_assistant_chat_message(conversation, response_text)
    except Exception as error:
        db.session.rollback()
        app.logger.error(f"Failed to save assistant response for conversation {conversation_id}: {error}", exc_info=True)
        return jsonify({'error': 'Failed to save response'}), 500

    return Response(f"data: {response_text}\n\n", mimetype='text/event-stream')


@app.route('/api/v1/chat/conversations/<int:conversation_id>/export', methods=['GET'])
@login_required
@limiter.limit("30 per minute")
def export_chat_conversation(conversation_id: int):
    conversation = _get_owned_chat_conversation(conversation_id)
    if not conversation:
        return jsonify({'error': 'Conversation not found'}), 404

    report = conversation.analysis_report
    transcript = report.transcript
    messages = ChatMessage.query.filter_by(
        conversation_id=conversation_id,
    ).order_by(ChatMessage.message_id.asc()).all()
    download_data = {
        'report_id': report.report_id,
        'transcript_id': transcript.transcript_id,
        'company': {
            'name': transcript.company.company_name if transcript.company else transcript.ticker_symbol,
            'ticker': transcript.ticker_symbol,
        },
        'conversation': {
            **_conversation_json(conversation),
            'export_date': datetime.now(timezone.utc).isoformat(),
            'messages': [
                {
                    'role': message.role,
                    'content': message.content,
                    'created_at': message.created_at.isoformat(),
                }
                for message in messages
            ],
        },
    }

    company = transcript.company.company_name if transcript.company else transcript.ticker_symbol
    filename = secure_filename(f"{company}_conversation_{conversation_id}.json")
    response = jsonify(download_data)
    response.headers['Content-Disposition'] = f'attachment; filename="{filename}"'
    response.headers['Content-Type'] = 'application/json'
    return response


@app.route('/api/v1/dashboard/chat/conversations', methods=['GET'])
@login_required
@limiter.limit("60 per minute")
def list_dashboard_chat_conversations():
    conversations = (
        DashboardChatConversation.query
        .filter_by(user_id=current_user.user_id)
        .order_by(
            DashboardChatConversation.updated_at.desc(),
            DashboardChatConversation.conversation_id.desc(),
        )
        .all()
    )
    return jsonify({
        'conversations': [
            _dashboard_conversation_json(conversation)
            for conversation in conversations
        ]
    })


@app.route('/api/v1/dashboard/chat/conversations', methods=['POST'])
@login_required
@limiter.limit("30 per hour")
def create_dashboard_chat_conversation():
    conversation = DashboardChatConversation(user_id=current_user.user_id)
    db.session.add(conversation)
    try:
        db.session.commit()
    except Exception as error:
        db.session.rollback()
        app.logger.error(
            f"Failed to create dashboard conversation for user {current_user.user_id}: {error}",
            exc_info=True,
        )
        return jsonify({'error': 'Failed to create conversation'}), 500
    return jsonify({'conversation': _dashboard_conversation_json(conversation)}), 201


@app.route(
    '/api/v1/dashboard/chat/conversations/<int:conversation_id>',
    methods=['GET'],
)
@login_required
@limiter.limit("60 per minute")
def get_dashboard_chat_conversation(conversation_id: int):
    conversation = _get_owned_dashboard_chat_conversation(conversation_id)
    if not conversation:
        return jsonify({'error': 'Conversation not found'}), 404

    messages = (
        DashboardChatMessage.query
        .filter_by(conversation_id=conversation_id)
        .order_by(DashboardChatMessage.message_id.asc())
        .all()
    )
    return jsonify({
        'conversation': _dashboard_conversation_json(conversation),
        'messages': [
            {
                'role': message.role,
                'content': message.content,
                'created_at': message.created_at.isoformat(),
            }
            for message in messages
        ],
    })


@app.route(
    '/api/v1/dashboard/chat/conversations/<int:conversation_id>',
    methods=['PATCH'],
)
@login_required
@limiter.limit("30 per minute")
def update_dashboard_chat_conversation(conversation_id: int):
    conversation = _get_owned_dashboard_chat_conversation(conversation_id)
    if not conversation:
        return jsonify({'error': 'Conversation not found'}), 404

    data = request.get_json(silent=True)
    if not isinstance(data, dict) or set(data) != {'title'}:
        return jsonify({'error': 'A title is required'}), 400
    title = data['title']
    if not isinstance(title, str) or not title.strip() or len(title.strip()) > 120:
        return jsonify({
            'error': 'title must be a non-empty string of at most 120 characters'
        }), 400

    conversation.title = title.strip()
    conversation.updated_at = datetime.now()
    try:
        db.session.commit()
    except Exception as error:
        db.session.rollback()
        app.logger.error(
            f"Failed to rename dashboard conversation {conversation_id}: {error}",
            exc_info=True,
        )
        return jsonify({'error': 'Failed to update conversation'}), 500
    return jsonify({'conversation': _dashboard_conversation_json(conversation)})


@app.route(
    '/api/v1/dashboard/chat/conversations/<int:conversation_id>',
    methods=['DELETE'],
)
@login_required
@limiter.limit("30 per minute")
def delete_dashboard_chat_conversation(conversation_id: int):
    conversation = _get_owned_dashboard_chat_conversation(conversation_id)
    if not conversation:
        return jsonify({'error': 'Conversation not found'}), 404

    try:
        db.session.delete(conversation)
        db.session.commit()
    except Exception as error:
        db.session.rollback()
        app.logger.error(
            f"Failed to delete dashboard conversation {conversation_id}: {error}",
            exc_info=True,
        )
        return jsonify({'error': 'Failed to delete conversation'}), 500
    return jsonify({'message': 'Conversation deleted'})


@app.route('/api/v1/dashboard/chat', methods=['POST'])
@login_required
@limiter.limit("20 per minute")
def chat_with_all_user_transcripts():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'error': 'A JSON request body is required'}), 400

    conversation_id = data.get('conversation_id')
    message = data.get('message')
    if (
        not isinstance(conversation_id, int)
        or not isinstance(message, str)
        or not message.strip()
    ):
        return jsonify({
            'error': 'A conversation_id and non-empty message are required'
        }), 400

    conversation = _get_owned_dashboard_chat_conversation(conversation_id)
    if not conversation:
        return jsonify({'error': 'Conversation not found'}), 404

    try:
        bot = _create_dashboard_chat_bot(conversation)
    except RuntimeError as error:
        app.logger.error(
            f"Dashboard chatbot unavailable for conversation {conversation_id}: {error}"
        )
        return jsonify({'error': str(error)}), 503
    except Exception as error:
        app.logger.error(
            f"Failed to initialize dashboard conversation {conversation_id}: {error}",
            exc_info=True,
        )
        return jsonify({'error': 'Failed to initialize chatbot'}), 500

    user_message = message.strip()
    try:
        provisional_title = _save_dashboard_user_chat_message(
            conversation,
            user_message,
        )
    except Exception as error:
        db.session.rollback()
        app.logger.error(
            f"Failed to save dashboard message for conversation {conversation_id}: {error}",
            exc_info=True,
        )
        return jsonify({'error': 'Failed to save message'}), 500

    try:
        response_text = bot.invoke(user_message)
    except Exception as error:
        db.session.rollback()
        app.logger.error(
            f"Dashboard chat response failed for conversation {conversation_id}: {error}",
            exc_info=True,
        )
        return jsonify({'error': 'Failed to generate response'}), 500

    try:
        _apply_generated_chat_title(
            bot,
            conversation,
            provisional_title,
            user_message,
            response_text,
        )
        _save_dashboard_assistant_chat_message(conversation, response_text)
    except Exception as error:
        db.session.rollback()
        app.logger.error(
            f"Failed to save dashboard response for conversation {conversation_id}: {error}",
            exc_info=True,
        )
        return jsonify({'error': 'Failed to save response'}), 500

    return jsonify({
        'response': response_text,
        'conversation_id': conversation_id,
    })


@app.route(
    '/api/v1/dashboard/chat/conversations/<int:conversation_id>/export',
    methods=['GET'],
)
@login_required
@limiter.limit("30 per minute")
def export_dashboard_chat_conversation(conversation_id: int):
    conversation = _get_owned_dashboard_chat_conversation(conversation_id)
    if not conversation:
        return jsonify({'error': 'Conversation not found'}), 404

    messages = (
        DashboardChatMessage.query
        .filter_by(conversation_id=conversation_id)
        .order_by(DashboardChatMessage.message_id.asc())
        .all()
    )
    download_data = {
        'conversation': {
            **_dashboard_conversation_json(conversation),
            'export_date': datetime.now(timezone.utc).isoformat(),
            'messages': [
                {
                    'role': message.role,
                    'content': message.content,
                    'created_at': message.created_at.isoformat(),
                }
                for message in messages
            ],
        },
    }
    response = jsonify(download_data)
    filename = secure_filename(
        f"dashboard_conversation_{conversation_id}.json"
    )
    response.headers['Content-Disposition'] = f'attachment; filename="{filename}"'
    response.headers['Content-Type'] = 'application/json'
    return response

# -----------------------------------------------------
# Error Handlers
# -----------------------------------------------------

@app.errorhandler(404)
def page_not_found(e):
    app.logger.warning(f"404 error: {request.path}")
    if request.path.startswith('/api/'):
        return jsonify({"error": "Not Found"}), 404
    return render_template('404.html'), 404

@app.errorhandler(500)
def internal_server_error(e):
    app.logger.error(f"500 error: {request.path}", exc_info=True)
    if request.path.startswith('/api/'):
        return jsonify({"error": "Internal Server Error"}), 500
    return render_template('500.html'), 500

@app.errorhandler(429)
def ratelimit_handler(e):
    app.logger.warning(f"Rate limit exceeded: {request.path} by {get_remote_address()}")
    if request.path.startswith('/api/'):
        return jsonify({"error": "Rate limit exceeded. Please try again later."}), 429
    return render_template('429.html'), 429

# -----------------------------------------------------
# Application Startup
# -----------------------------------------------------

if __name__ == '__main__':
    with app.app_context():
        try:
            db.create_all()
            report_columns = {
                column["name"]
                for column in inspect(db.engine).get_columns("analysis_reports")
            }
            if "mistral_analysis_json" not in report_columns:
                with db.engine.begin() as connection:
                    connection.execute(
                        text("ALTER TABLE analysis_reports ADD COLUMN mistral_analysis_json JSON")
                    )
            conversation_columns = {
                column["name"]
                for column in inspect(db.engine).get_columns("chat_conversations")
            }
            if "search_scope" not in conversation_columns:
                with db.engine.begin() as connection:
                    connection.execute(text(
                        "ALTER TABLE chat_conversations "
                        "ADD COLUMN search_scope VARCHAR(32) "
                        "NOT NULL DEFAULT 'current_transcript'"
                    ))
            app.logger.info("Database initialized")
            
            # Create test user
            if not data_manager.get_user_by_username("testuser"):
                data_manager.create_user("testuser", "test@example.com", "password123")
                app.logger.info("Test user created")
            
            app.logger.info("Application ready")
            
        except Exception as e:
            app.logger.error(f"Initialization error: {e}", exc_info=True)
    
    app.run(debug=True, host='0.0.0.0', port=5000)
