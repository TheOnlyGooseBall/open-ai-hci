"""Example 1: the original prototype, rebuilt on the SDK.

Run:  python examples/01_mouse_hud_demo.py

What you get (identical to the single-file prototype):
  * index fingertip moves the OS cursor (EMA smoothing 0.20, 1280x720 capture, every 2nd frame)
  * thumb + index pinch (< 45 px) = left-click hold / drag
  * sharp horizontal head flick (> 28 px, 1.2 s cooldown) = right click
  * diagnostic HUD with colour-coded pinch state. Press 'q' to quit.
  * PyAutoGUI failsafe: throw the physical mouse into a screen corner to abort.
"""
from open_ai_hci import HCIConfig, HCIEngine

# The defaults already ARE the prototype. They are spelled out here so you can see (and tweak) every knob.
config = HCIConfig()
config.camera.width, config.camera.height = 1280, 720
config.camera.frame_skip = 2                  # process every 2nd frame
config.smoothing.kind, config.smoothing.alpha = "ema", 0.20
config.hand.pinch_threshold_px = 45           # pinch when the thumb-index distance is < 45 px
config.face.flick_threshold_px = 28           # head flick: |dx| > 28 and |dx| > 3 * |dy| ...
config.face.flick_cooldown_s = 1.2            # ... at most once every 1.2 s
config.mouse.failsafe = True

# For a steadier cursor, swap in a built-in profile instead:  HCIConfig.from_profile("precise")

if __name__ == "__main__":
    hci = HCIEngine(config)
    print("Pinch = click/drag, sharp head flick = right click. Press 'q' to quit.")
    hci.run(show_hud=True)
