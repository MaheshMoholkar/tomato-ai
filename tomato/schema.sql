-- Applied by every service at startup (see db.migrate), so every statement
-- must be safe to run again: IF NOT EXISTS everywhere.

CREATE EXTENSION IF NOT EXISTS vector;
