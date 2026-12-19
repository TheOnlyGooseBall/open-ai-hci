# Security policy

## Supported versions

Only the latest release receives fixes.

## Reporting a vulnerability

Please do not open a public issue. Use GitHub's **Report a vulnerability** button on the repository's Security tab
(private vulnerability reporting). Include the version, your operating system, and steps to reproduce.

You can expect a first reply within a week.

## What matters most here

- The WebSocket bridge listens on `127.0.0.1` by default and refuses other addresses unless a token is set.
  See [docs/plugins-and-security.md](docs/plugins-and-security.md).
- Plugins are never loaded automatically; a plugin runs with your user's permissions.
- The optional audit log never records cursor movement or landmarks.
