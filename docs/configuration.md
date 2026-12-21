# Configuration

```python
from open_ai_hci import HCIConfig, HCIEngine

cfg = HCIConfig()                          # prototype defaults
cfg = HCIConfig.from_profile("precise")    # "default" | "precise" | "fast" | "accessibility"
cfg.hand.pinch_threshold_px = 55
cfg.smoothing.kind = "one_euro"            # "ema" | "one_euro" | "kalman" | "none"
cfg.smoothing.screen_margin = 0.1          # reach the screen corners without stretching your arm
cfg.camera.source = "recording.mp4"        # camera index, video file, or stream URL

cfg.save("my_profile.json")                # .yaml / .yml works too (pip install pyyaml)
hci = HCIEngine(HCIConfig.load("my_profile.json"))     # or: HCIEngine("accessibility")
```

The desktop GUI writes the same format (`config.yaml`; run it with `open-ai-hci --config config.yaml`). Pause and resume from code with `hci.pause()`, `hci.resume()`, `hci.toggle_pause()` and `hci.paused`; push new settings into a running engine with `hci.apply_config(cfg)`.

Invalid values are rejected with a readable list of every problem (`cfg.validate()` runs automatically on load). All options are plain dataclasses under `open_ai_hci/config.py`.

**Profiles:** `precise` = One-Euro smoothing + every frame + pinch hysteresis; `fast` = 640×480, lighter smoothing; `accessibility` = steadier cursor, easier pinch (60 px), longer pause hold; `prototype` = exact v0.1.0 behaviour (head-flick right click).

### Settings added in v0.4.0

| Key | Default | Meaning |
|---|---|---|
| `plugins.load` / `plugins.options` | `[]` / `{}` | names of installed plugins to enable, and their constructor options |
| `websocket.token` | `""` (or `OPEN_AI_HCI_WS_TOKEN`) | shared secret clients must present; **required** when `websocket.host` is not a loopback address |
| `websocket.allowed_origins` | `[]` | browser origins allowed to connect (empty = no check) |
| `audit.enabled` / `audit.path` / `audit.max_mb` | off / `open-ai-hci-audit.jsonl` / 5 | audit log file and the size at which it rotates (0 = never) |
| `dwell.enabled` / `dwell_s` / `radius_px` / `button` | off / 1.0 / 30 / `left` | hold still for `dwell_s` inside `radius_px`, then click (`left`, `right` or `double`) |
| `mouse.click_on_dwell` | on | whether the mouse action performs the dwell click |

### Smoothing

| `smoothing.kind` | Character |
|---|---|
| `ema` (default) | the prototype's exponential average, `y += (x − y) · alpha` |
| `one_euro` | adaptive: steady when you hold still, low-lag when you move fast. Tune `one_euro_min_cutoff` (lower = steadier) and `one_euro_beta` (higher = less lag in fast motion) |
| `kalman` | constant-velocity Kalman filter: best jitter rejection, a little lag |
| `none` | raw |
