-- Runs once, the first time the container starts with an empty data volume.
-- Integration tests get their own database so they can truncate tables freely.
CREATE DATABASE jobsearch_test OWNER jobsearch;
