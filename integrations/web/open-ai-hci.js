/*!
 * open-ai-hci.js - browser / Node client for the open-ai-hci WebSocket bridge.
 *
 * Start the bridge (loopback only, nothing leaves this computer):
 *     open-ai-hci run --websocket            # or tick "WebSocket Bridge" in `open-ai-hci gui`
 *
 * Use it:
 *     const hci = new OpenAIHCI("ws://127.0.0.1:8765");
 *     hci.on("pinch_start", (d) => console.log("pinch at", d.x, d.y));
 *     hci.on("zoom", (d) => console.log("zoom steps", d.steps, "scale", d.scale));
 *     hci.onFrame((f) => draw(f));           // hands (21 pts), poses (33 pts), objects, cursor ...
 *     hci.connect();
 *
 * With an access token on the bridge (`open-ai-hci run --websocket --ws-token SECRET`):
 *     const hci = new OpenAIHCI("ws://127.0.0.1:8765", { token: "SECRET" });   // sent as the first message
 *
 * Messages (see open_ai_hci/actions/websocket_bridge.py):
 *     {"type":"hello","version","events","landmarks"}  once per connection
 *     {"type":"event","name","timestamp","frame","source","data"}
 *     {"type":"frame","width","height","hands":[{"handedness","score","landmarks":[[x,y,z]x21]}],
 *      "poses":[{"landmarks":[[x,y,z]x33],"visibility":[...]}],"objects":[{"label","score","bbox":[x,y,w,h]}],
 *      "cursor":{"x","y","active"},"pinch","paused", ...}   landmarks are 0..1; bbox is in frame pixels.
 *
 * MIT licence. No dependencies. Works in any current browser and in Node >= 22 (global WebSocket).
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.OpenAIHCI = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  /** Bones between the 21 hand landmarks (MediaPipe numbering). */
  var HAND_CONNECTIONS = [
    [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
    [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17],
  ];
  /** Bones between the 33 body landmarks. */
  var POSE_CONNECTIONS = [
    [0, 1], [1, 2], [2, 3], [3, 7], [0, 4], [4, 5], [5, 6], [6, 8], [9, 10], [11, 12], [11, 13], [13, 15],
    [15, 17], [15, 19], [15, 21], [17, 19], [12, 14], [14, 16], [16, 18], [16, 20], [16, 22], [18, 20],
    [11, 23], [12, 24], [23, 24], [23, 25], [24, 26], [25, 27], [26, 28], [27, 29], [28, 30], [29, 31],
    [30, 32], [27, 31], [28, 32],
  ];
  var COLORS = { Left: "#3b9bff", Right: "#4cd964", Other: "#cccccc", pose: "#e07bff", object: "#ffdd00", cursor: "#ffa500" };

  function OpenAIHCI(url, options) {
    options = options || {};
    this.url = url || "ws://127.0.0.1:8765";
    this.reconnect = options.reconnect !== false; // retry after a lost connection
    this.reconnectDelayMs = options.reconnectDelayMs || 1500;
    this.token = options.token || null; // bridge access token (websocket.token); sent as the very first message
    this.events = options.events || null; // e.g. ["pinch_start", "zoom"]; null = everything the bridge forwards
    this.hello = null;
    this.latestFrame = null;
    this.connected = false;
    this._handlers = {};
    this._frameHandlers = [];
    this._statusHandlers = [];
    this._ws = null;
    this._closedByUser = false;
    this._timer = null;
    this._WebSocket = options.WebSocket || (typeof WebSocket !== "undefined" ? WebSocket : null);
  }

  /** Listen to an event by name ("pinch_start", "zoom_in", "left_hand_pinch_start", "*" for all). Returns `this`. */
  OpenAIHCI.prototype.on = function (name, fn) {
    (this._handlers[name] = this._handlers[name] || []).push(fn);
    return this;
  };
  /** Remove a listener added with `on`. */
  OpenAIHCI.prototype.off = function (name, fn) {
    var list = this._handlers[name] || [];
    this._handlers[name] = list.filter(function (f) { return f !== fn; });
    return this;
  };
  /** Called with every per-frame landmark message (needs `websocket.stream_landmarks`, on by default). */
  OpenAIHCI.prototype.onFrame = function (fn) { this._frameHandlers.push(fn); return this; };
  /** Called with ("connected" | "disconnected" | "error", detail). */
  OpenAIHCI.prototype.onStatus = function (fn) { this._statusHandlers.push(fn); return this; };

  OpenAIHCI.prototype._status = function (state, detail) {
    this._statusHandlers.forEach(function (fn) { try { fn(state, detail); } catch (e) { console.error(e); } });
  };

  OpenAIHCI.prototype.connect = function () {
    var self = this;
    if (!this._WebSocket) throw new Error("No WebSocket implementation (use a browser or Node >= 22)");
    this._closedByUser = false;
    clearTimeout(this._timer);
    var ws = new this._WebSocket(this.url);
    this._ws = ws;
    ws.onopen = function () {
      self.connected = true;
      if (self.token) self.send({ type: "auth", token: self.token }); // must precede everything else
      if (self.events) self.send({ type: "subscribe", events: self.events });
      self._status("connected", self.url);
    };
    ws.onmessage = function (m) { self._dispatch(m.data); };
    ws.onerror = function (e) { self._status("error", e && e.message ? e.message : "connection error"); };
    ws.onclose = function () {
      var was = self.connected;
      self.connected = false;
      if (was) self._status("disconnected", self.url);
      if (self.reconnect && !self._closedByUser) self._timer = setTimeout(function () { self.connect(); }, self.reconnectDelayMs);
    };
    return this;
  };

  OpenAIHCI.prototype.close = function () {
    this._closedByUser = true;
    clearTimeout(this._timer);
    if (this._ws) this._ws.close();
  };

  /** Send a JSON message to the bridge: {type:"subscribe", events:[...]} or {type:"ping"}. */
  OpenAIHCI.prototype.send = function (obj) {
    if (this._ws && this.connected) this._ws.send(JSON.stringify(obj));
  };
  OpenAIHCI.prototype.subscribe = function (names) { this.events = names; this.send({ type: "subscribe", events: names }); };
  OpenAIHCI.prototype.ping = function () { this.send({ type: "ping" }); };

  OpenAIHCI.prototype._dispatch = function (raw) {
    var msg;
    try { msg = JSON.parse(raw); } catch (e) { return; }
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "hello") this.hello = msg;
    else if (msg.type === "frame") {
      this.latestFrame = msg;
      this._frameHandlers.forEach(function (fn) { try { fn(msg); } catch (e) { console.error(e); } });
    } else if (msg.type === "event") {
      var detail = Object.assign({ name: msg.name, timestamp: msg.timestamp, frame: msg.frame, source: msg.source }, msg.data || {});
      var call = function (fn) { try { fn(detail, msg); } catch (e) { console.error(e); } };
      (this._handlers[msg.name] || []).forEach(call);
      (this._handlers["*"] || []).forEach(call);
    }
  };

  /**
   * Draw one `frame` message on a 2D canvas context: hands (blue = left, green = right), body skeleton, object boxes,
   * the cursor hand's index fingertip. `width` / `height` are the canvas size in pixels.
   * options: {hands, pose, objects, cursor, labels, mirror}   (all true except mirror)
   */
  OpenAIHCI.drawFrame = function (ctx, frame, width, height, options) {
    var o = Object.assign({ hands: true, pose: true, objects: true, cursor: true, labels: true, mirror: false }, options || {});
    var X = function (v) { return (o.mirror ? 1 - v : v) * width; };
    var Y = function (v) { return v * height; };
    var line = function (pts, bones, color, visibility) {
      ctx.strokeStyle = color; ctx.lineWidth = 3; ctx.lineCap = "round";
      bones.forEach(function (b) {
        var a = pts[b[0]], c = pts[b[1]];
        if (!a || !c) return;
        if (visibility && (visibility[b[0]] < 0.4 || visibility[b[1]] < 0.4)) return;
        ctx.beginPath(); ctx.moveTo(X(a[0]), Y(a[1])); ctx.lineTo(X(c[0]), Y(c[1])); ctx.stroke();
      });
    };
    var dots = function (pts, color, visibility) {
      pts.forEach(function (p, i) {
        if (visibility && visibility[i] < 0.4) return;
        ctx.fillStyle = "#fff"; ctx.beginPath(); ctx.arc(X(p[0]), Y(p[1]), 5, 0, 6.2832); ctx.fill();
        ctx.fillStyle = color; ctx.beginPath(); ctx.arc(X(p[0]), Y(p[1]), 3.5, 0, 6.2832); ctx.fill();
      });
    };
    var text = function (s, x, y, color) {
      ctx.font = "bold 13px system-ui, sans-serif"; ctx.lineWidth = 3; ctx.strokeStyle = "#000"; ctx.strokeText(s, x, y);
      ctx.fillStyle = color; ctx.fillText(s, x, y);
    };
    if (o.objects && frame.objects) {
      var sx = width / (frame.width || width), sy = height / (frame.height || height);
      frame.objects.forEach(function (ob) {
        var b = ob.bbox, x = o.mirror ? width - (b[0] + b[2]) * sx : b[0] * sx;
        ctx.strokeStyle = COLORS.object; ctx.lineWidth = 2; ctx.strokeRect(x, b[1] * sy, b[2] * sx, b[3] * sy);
        text(ob.label + " " + Math.round(ob.score * 100) + "%", x + 2, Math.max(14, b[1] * sy - 5), COLORS.object);
      });
    }
    if (o.pose && frame.poses) {
      frame.poses.forEach(function (p) { line(p.landmarks, POSE_CONNECTIONS, COLORS.pose, p.visibility); dots(p.landmarks, COLORS.pose, p.visibility); });
    }
    if (o.hands && frame.hands) {
      frame.hands.forEach(function (h) {
        var color = COLORS[h.handedness] || COLORS.Other;
        line(h.landmarks, HAND_CONNECTIONS, color); dots(h.landmarks, color);
        if (o.labels) text((h.handedness || "HAND").toUpperCase(), X(h.landmarks[0][0]) - 18, Y(h.landmarks[0][1]) + 26, color);
      });
      if (o.cursor && frame.hands.length) {
        var tip = frame.hands[0].landmarks[8], px = X(tip[0]), py = Y(tip[1]);
        ctx.strokeStyle = COLORS.cursor; ctx.lineWidth = 2;
        ctx.beginPath(); ctx.arc(px, py, 14, 0, 6.2832); ctx.stroke();
        if (frame.pinch) text(frame.pinch, px + 20, py - 18, COLORS.cursor);
      }
    }
  };

  OpenAIHCI.HAND_CONNECTIONS = HAND_CONNECTIONS;
  OpenAIHCI.POSE_CONNECTIONS = POSE_CONNECTIONS;
  OpenAIHCI.COLORS = COLORS;
  return OpenAIHCI;
});
