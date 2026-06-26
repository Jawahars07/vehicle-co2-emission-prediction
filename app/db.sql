-- Minimal schema for the Flask app's login/register.
-- Passwords are stored as salted hashes (werkzeug), so the column is wide.

CREATE DATABASE IF NOT EXISTS fuel;
USE fuel;

CREATE TABLE IF NOT EXISTS users (
    id       INT AUTO_INCREMENT PRIMARY KEY,
    email    VARCHAR(120) UNIQUE NOT NULL,
    password VARCHAR(255) NOT NULL
);
