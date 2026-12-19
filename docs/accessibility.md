# Accessibility: dwell click

## Dwell click (accessibility)

`open-ai-hci --dwell` (or `dwell.enabled`, or the GUI check box): hold the cursor still for `dwell.dwell_s` (default 1 s) within `dwell.radius_px` and it clicks (`dwell.button`: `left`, `right` or `double`). It never fires while paused, while a pinch is held or when the hand is lost, and the cursor must leave the radius before the next click. Events: `dwell_progress` (0..1, for a progress ring), `dwell_click`, `dwell_cancel`.
