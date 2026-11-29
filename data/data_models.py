# Data models for the application

from flask_sqlalchemy import SQLAlchemy  # type: ignore[import-not-found]
from sqlalchemy import CheckConstraint, UniqueConstraint  # type: ignore[import-not-found]
from datetime import datetime
from flask_login import UserMixin  # type: ignore[import-not-found]
from werkzeug.security import generate_password_hash, check_password_hash
import re

db = SQLAlchemy()

def get_current_datetime():
    return datetime.now()

class User(UserMixin, db.Model):
    """Contains all instances of users"""
    __tablename__ = "users"
    
    user_id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)
    active = db.Column('is_active', db.Boolean, default=True, nullable=False)  # persist as 'is_active' but avoid overriding UserMixin property
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    analysis_reports = db.relationship('AnalysisReport', back_populates='user', lazy='dynamic')
    transcripts = db.relationship('EarningsCallTranscript', back_populates='user', lazy='dynamic')
    dashboard_chat_conversations = db.relationship(
        'DashboardChatConversation',
        back_populates='user',
        cascade='all, delete-orphan',
        lazy=True,
    )

    def __repr__(self):
        return f"<User {self.username}"

    def get_id(self):
        return str(self.user_id)

    def set_password(self, password):
        """Hash and set the user's password."""
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        """Check if the provided password matches the hashed password."""
        return check_password_hash(self.password_hash, password)

    @property
    def is_active(self) -> bool:
        """Flask-Login compatibility property backed by the 'active' column."""
        return bool(self.active)

    @is_active.setter
    def is_active(self, value: bool) -> None:
        self.active = bool(value)

    @staticmethod
    def validate_username_format(username: str) -> bool:
        """Validate username: 2+ chars, letters/numbers/_/- only."""
        if not isinstance(username, str):
            return False
        return bool(re.fullmatch(r'[A-Za-z0-9_-]{2,}', username))

class Company(db.Model):
    """Stores static metadata about companies whose earnings calls will be analyzed."""
    __tablename__ = "companies"
    ticker_symbol = db.Column(db.String(16), primary_key=True)
    company_name = db.Column(db.String(255), nullable=False)
    logo_url = db.Column(db.String(512))

    transcripts = db.relationship("EarningsCallTranscript", back_populates="company", lazy=True)

    def __repr__(self):
        return f"<Company {self.ticker_symbol} - {self.company_name}>"

class EarningsCallTranscript(db.Model):
    """Stores the earnings call transcripts. Each transcript is owned by a user."""
    __tablename__ = "earnings_call_transcripts"
    transcript_id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.user_id"), nullable=False)
    ticker_symbol = db.Column(db.String(16), db.ForeignKey("companies.ticker_symbol"), nullable=False)
    fiscal_year = db.Column(db.Integer, nullable=False)
    fiscal_quarter = db.Column(db.Integer, nullable=False)
    call_date = db.Column(db.DateTime)
    transcript_raw = db.Column(db.JSON, nullable=False)
    transcript_split = db.Column(db.JSON, nullable=True)
    source_url = db.Column(db.String(1024))

    company = db.relationship("Company", back_populates="transcripts", lazy=True)
    user = db.relationship("User", back_populates="transcripts", lazy=True)
    analysis_reports = db.relationship("AnalysisReport", back_populates="transcript", lazy=True, cascade="all, delete-orphan")

    __table_args__ = (UniqueConstraint('user_id', 'ticker_symbol', 'fiscal_year', 'fiscal_quarter', name='_user_company_period_uc'),)

    def __repr__(self):
        return f"<Transcript {self.transcript_id} {self.ticker_symbol} Q{self.fiscal_quarter} {self.fiscal_year} (user={self.user_id})>"

class AnalysisReport(db.Model):
    """
    Stores AI-generated analysis for a transcript.
    Each analysis report is owned by a user and linked to a specific transcript.
    """
    __tablename__ = 'analysis_reports'
    report_id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.user_id'), nullable=False)
    transcript_id = db.Column(db.Integer, db.ForeignKey('earnings_call_transcripts.transcript_id'), nullable=False)
    analysis_date = db.Column(db.DateTime, nullable=False, default=get_current_datetime)
    mistral_analysis_json = db.Column(db.JSON)

    # Relationships
    user = db.relationship('User', foreign_keys=[user_id], back_populates='analysis_reports', lazy=True)
    transcript = db.relationship(
        'EarningsCallTranscript',
        foreign_keys=[transcript_id],
        back_populates='analysis_reports',
        lazy=True
    )
    chat_conversations = db.relationship(
        'ChatConversation',
        back_populates='analysis_report',
        cascade='all, delete-orphan',
        lazy=True,
    )

    # enforce uniqueness: one analysis report per user/transcript/date
    __table_args__ = (UniqueConstraint('user_id', 'transcript_id', 'analysis_date',
                                       name='_user_transcript_date_uc'),)

    def __repr__(self):
        return f"<AnalysisReport {self.report_id} on Transcript {self.transcript_id} for User {self.user_id} ({self.analysis_date.isoformat()})>"


class ChatConversation(db.Model):
    """A persistent chatbot conversation belonging to one analysis report."""
    __tablename__ = 'chat_conversations'
    __table_args__ = (
        CheckConstraint(
            "search_scope IN ('current_transcript', 'my_transcripts')",
            name='ck_chat_conversations_search_scope',
        ),
    )

    conversation_id = db.Column(db.Integer, primary_key=True)
    report_id = db.Column(
        db.Integer,
        db.ForeignKey('analysis_reports.report_id', ondelete='CASCADE'),
        nullable=False,
        index=True,
    )
    title = db.Column(db.String(120), nullable=False, default='New conversation')
    search_scope = db.Column(
        db.String(32),
        nullable=False,
        default='current_transcript',
        server_default='current_transcript',
    )
    created_at = db.Column(db.DateTime, nullable=False, default=get_current_datetime)
    updated_at = db.Column(
        db.DateTime,
        nullable=False,
        default=get_current_datetime,
        onupdate=get_current_datetime,
    )

    analysis_report = db.relationship(
        'AnalysisReport',
        back_populates='chat_conversations',
        lazy=True,
    )
    messages = db.relationship(
        'ChatMessage',
        back_populates='conversation',
        cascade='all, delete-orphan',
        order_by='ChatMessage.message_id',
        lazy=True,
    )


class ChatMessage(db.Model):
    """A single user or assistant message in a persistent conversation."""
    __tablename__ = 'chat_messages'
    __table_args__ = (
        CheckConstraint("role IN ('user', 'assistant')", name='ck_chat_messages_role'),
    )

    message_id = db.Column(db.Integer, primary_key=True)
    conversation_id = db.Column(
        db.Integer,
        db.ForeignKey('chat_conversations.conversation_id', ondelete='CASCADE'),
        nullable=False,
        index=True,
    )
    role = db.Column(db.String(16), nullable=False)
    content = db.Column(db.Text, nullable=False)
    created_at = db.Column(db.DateTime, nullable=False, default=get_current_datetime)

    conversation = db.relationship(
        'ChatConversation',
        back_populates='messages',
        lazy=True,
    )


class DashboardChatConversation(db.Model):
    """A persistent user-owned conversation that searches all of their transcripts."""
    __tablename__ = 'dashboard_chat_conversations'

    conversation_id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(
        db.Integer,
        db.ForeignKey('users.user_id', ondelete='CASCADE'),
        nullable=False,
        index=True,
    )
    title = db.Column(db.String(120), nullable=False, default='New conversation')
    created_at = db.Column(db.DateTime, nullable=False, default=get_current_datetime)
    updated_at = db.Column(
        db.DateTime,
        nullable=False,
        default=get_current_datetime,
        onupdate=get_current_datetime,
    )

    user = db.relationship('User', back_populates='dashboard_chat_conversations')
    messages = db.relationship(
        'DashboardChatMessage',
        back_populates='conversation',
        cascade='all, delete-orphan',
        order_by='DashboardChatMessage.message_id',
        lazy=True,
    )


class DashboardChatMessage(db.Model):
    """A message in a user-owned dashboard-wide chatbot conversation."""
    __tablename__ = 'dashboard_chat_messages'
    __table_args__ = (
        CheckConstraint(
            "role IN ('user', 'assistant')",
            name='ck_dashboard_chat_messages_role',
        ),
    )

    message_id = db.Column(db.Integer, primary_key=True)
    conversation_id = db.Column(
        db.Integer,
        db.ForeignKey('dashboard_chat_conversations.conversation_id', ondelete='CASCADE'),
        nullable=False,
        index=True,
    )
    role = db.Column(db.String(16), nullable=False)
    content = db.Column(db.Text, nullable=False)
    created_at = db.Column(db.DateTime, nullable=False, default=get_current_datetime)

    conversation = db.relationship(
        'DashboardChatConversation',
        back_populates='messages',
        lazy=True,
    )
