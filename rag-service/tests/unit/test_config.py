import os
import unittest
from unittest.mock import patch

from app.core.config import database_url


class DatabaseUrlTests(unittest.TestCase):
    def test_supported_uri_schemes_preserve_connection_parameters(self):
        authority = "test:a%2Fb%40c@localhost:5432/legal?sslmode=require"
        for scheme in ("postgresql", "postgresql+asyncpg", "postgresql+psycopg"):
            with self.subTest(scheme=scheme), patch.dict(os.environ, DATABASE_URL=f"{scheme}://{authority}"):
                self.assertEqual(database_url(), "postgresql://" + authority)
