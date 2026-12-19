# Plugins, bridge security and the audit log

## Plugins

A plugin is an ordinary pip package that registers a class under an entry-point group. Nothing installed is ever started for you: you opt in by name.

```toml
# the plugin's pyproject.toml
[project.entry-points."open_ai_hci.actions"]
beep = "my_package.beep:BeepAction"          # also: open_ai_hci.sensors, open_ai_hci.processors
```

```bash
open-ai-hci plugins                 # list what is installed (nothing is imported)
open-ai-hci --plugin beep           # run with it
```

```yaml
# config.yaml
plugins:
  load: [beep]
  options:
    beep: {volume: 0.5}             # passed to BeepAction(volume=0.5)
```

In code: `engine.add_plugin("beep", volume=0.5)`. The class must subclass `BaseSensor`, `BaseProcessor` or `BaseAction`; broken or mismatched plugins raise a clear `PluginError` instead of a stack trace from inside someone else's package.

## Bridge security and the audit log

- `open-ai-hci --websocket --ws-token SECRET` (or `websocket.token`, or the `OPEN_AI_HCI_WS_TOKEN` variable) makes clients prove they know the secret: connect to `ws://127.0.0.1:8765/?token=SECRET`, or send `{"type":"auth","token":"SECRET"}` first (the JavaScript client takes `{token: "SECRET"}`, the Unity receiver has an *Access Token* field). Clients without it are closed and receive nothing. Binding to anything other than a loopback address **requires** a token.
- `websocket.allowed_origins: ["http://localhost:8000"]` stops other web pages in your browser from talking to the bridge.
- `open-ai-hci --audit audit.jsonl` (or `audit.enabled`) records what was performed, one JSON object per line: clicks, voice / LLM intents, bound hotkeys, pause / resume, profile switches, and bridge client connects and failed logins. Cursor movement and landmarks are never written. The file is plain text and can contain text you dictated, so treat it like a log, not a secret store.
