"""Database session management."""

from contextlib import contextmanager
from typing import Generator, Optional
import os

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session

from ..config import get_settings
from .models import Base


class DatabaseSession:
    """Database session manager."""

    def __init__(self, database_url: Optional[str] = None):
        """Initialize database session manager.

        Args:
            database_url: Database connection URL. Uses settings if None.
        """
        settings = get_settings()
        self.database_url = database_url or settings.database_url

        # Create engine
        self.engine = create_engine(
            self.database_url,
            echo=settings.debug,
            connect_args={"check_same_thread": False} if "sqlite" in self.database_url else {},
        )

        # Create session factory
        self.SessionLocal = sessionmaker(
            autocommit=False,
            autoflush=False,
            bind=self.engine,
        )

    def create_tables(self) -> None:
        """Create all database tables."""
        Base.metadata.create_all(bind=self.engine)

    def drop_tables(self) -> None:
        """Drop all database tables."""
        Base.metadata.drop_all(bind=self.engine)

    def get_session(self) -> Session:
        """Get a new database session.

        Returns:
            SQLAlchemy Session instance.
        """
        return self.SessionLocal()

    @contextmanager
    def session_scope(self) -> Generator[Session, None, None]:
        """Provide a transactional scope around operations.

        Yields:
            Database session.
        """
        session = self.SessionLocal()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()


# Global database session instance
_db_session: Optional[DatabaseSession] = None


def init_db(database_url: Optional[str] = None) -> DatabaseSession:
    """Initialize the database.

    Args:
        database_url: Optional database URL override.

    Returns:
        DatabaseSession instance.
    """
    global _db_session
    _db_session = DatabaseSession(database_url)
    _db_session.create_tables()
    return _db_session


def get_db() -> Generator[Session, None, None]:
    """Get database session dependency for FastAPI.

    Yields:
        Database session.
    """
    global _db_session

    if _db_session is None:
        _db_session = DatabaseSession()
        _db_session.create_tables()

    session = _db_session.get_session()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_db_session() -> DatabaseSession:
    """Get the global database session manager.

    Returns:
        DatabaseSession instance.
    """
    global _db_session

    if _db_session is None:
        _db_session = DatabaseSession()
        _db_session.create_tables()

    return _db_session
