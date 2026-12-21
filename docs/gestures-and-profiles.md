# Gestures, profiles, objects and pose

## Per-app automatic profile switching

`apps.enabled = True` starts `AppContextProcessor`, which polls the **active window** (stdlib `ctypes` on Windows; `osascript` on macOS; `xdotool` / `xprop` on Linux/X11, nothing extra to install) and emits `app_changed(app_name, window_title)` and `app_profile_changed(profile)`. Profiles map app names to gesture → hotkey bindings and temporary setting overrides:

```yaml
apps:
  enabled: true
  profiles:
    chrome:                        # the name is the pattern when there is no "match"
      bindings: {gesture_peace: alt+left, zoom_in: ctrl+plus, zoom_out: ctrl+minus}
    powerpoint:
      match: [powerpnt, powerpoint]
      bindings: {left_hand_pinch_start: left, right_hand_pinch_start: right}   # a key name = press it
    vlc:
      bindings: {pinch_start: space}                  # pinch = play / pause
      overrides: {hand.pinch_threshold_px: 55}        # reverted when you leave VLC
```

Patterns are case-insensitive substrings of the app name or window title (`re:<regex>` for a regular expression); the first matching profile wins, `apps.default_profile` applies otherwise. A binding is `ctrl+t`, `press:enter` or `type:hello`. The GUI's **App Profiles** tab edits all of this visually (it can read the name of the window you switch to). On Wayland the focused window is not exposed, so no profile switches there.

## Two-hand gestures, left / right hands

Set `hand.two_hand_enabled = True` (GUI: *Two-hand gestures*, CLI: `--two-hand`). Both hands are tracked; the **right hand drives the cursor** (`hand.primary`). New events:

| Event | Payload | Fired when |
|---|---|---|
| `left_hand_pinch_start` / `_end`, `right_hand_pinch_start` / `_end` | `hand, x, y, distance` / `hand, reason` | that hand's thumb + index pinch (also available with `hand.max_hands = 2` alone). `left_pinch_start` / `left_pinch_end` are aliases for the left hand |
| `zoom_start`, `zoom`, `zoom_in`, `zoom_out`, `zoom_end` | `scale, steps, distance, x, y` | **both** hands pinching and moving apart (`zoom_in`) or together (`zoom_out`); `hand.zoom_px_per_step` sets the sensitivity. The mouse action turns it into **Ctrl + mouse wheel** (`mouse.zoom_with_ctrl_wheel`) |
| `control_paused` / `control_resumed` with `via="two_fists"` | | both fists shown for ~70 ms: pauses / resumes **immediately** (no 1 s hold) |

> **Naming note:** there is deliberately no `right_pinch` alias for the right hand. `right_pinch_start` / `right_pinch_end` already mean the thumb + *middle-finger* pinch that right-clicks, so the right hand's index pinch is `right_hand_pinch_start`.

While two hands are visible, a single-hand pinch click waits `hand.two_hand_click_delay_s` (0.12 s) so the first hand of a zoom does not click. Off by default: the single-hand behaviour of v0.2 is unchanged.

## Objects and body pose

`object.enabled = True` adds `ObjectSensor` (MediaPipe `ObjectDetector`, `efficientdet_lite0`, about 7 MB downloaded once to `~/.cache/open_ai_hci/models`). It runs on every 3rd processed frame and emits `objects_detected(objects=[{"label","score","bbox"}])` when the set of objects changes; the labels also reach the LLM router as context (*"what is on my desk"*). `pose.enabled = True` adds the 33-joint body skeleton (`PoseSensor`). Hand, pose and object sensors run side by side; each one is opt-in and a sensor that cannot start (for example a blocked model download) is reported in the GUI's Engine tab instead of stopping the others. Switching them on in the GUI starts them on the fly.
