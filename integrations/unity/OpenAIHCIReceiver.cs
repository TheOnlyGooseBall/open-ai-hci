// OpenAIHCIReceiver.cs - Unity receiver for the open-ai-hci WebSocket bridge.
//
// Setup
//   1. On the computer with the camera:  pip install "open-ai-hci[ai]"   then   open-ai-hci run --websocket
//      (or tick "WebSocket Bridge" in `open-ai-hci gui`). The bridge only listens on 127.0.0.1 by default.
//   2. Copy this single file into your Unity project's Assets folder and add the component to any GameObject.
//   3. React to gestures from your own scripts:
//          var hci = FindObjectOfType<OpenAIHCIReceiver>();
//          hci.EventReceived += e => { if (e.Name == "pinch_start") Fire(); };
//          hci.FrameReceived += f => { if (f.Hands.Count > 0) cursor.position = f.Hands[0].Landmark(8); };
//
// Works in the Editor and in Windows / macOS / Linux / Android / iOS players (System.Net.WebSockets).
// WebGL builds cannot use System.Net.WebSockets: use integrations/web/open-ai-hci.js there instead.
// No packages needed: a small JSON reader is included at the bottom of this file. Tested against Unity 2021.3+.
//
// Wire protocol: see open_ai_hci/actions/websocket_bridge.py ("hello", "event", "frame"; landmarks are 0..1).
// All callbacks run on Unity's main thread (Update), so you can touch GameObjects from them directly.

using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Globalization;
using System.Net.WebSockets;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using UnityEngine;

namespace OpenAIHCI
{
    /// <summary>One forwarded event, e.g. Name = "pinch_start" or "zoom_in".</summary>
    public class HCIEvent
    {
        public string Name;
        public double Timestamp;
        public int FrameIndex;
        public string Source;
        /// <summary>The event payload (x, y, hand, steps, scale ... depending on the event).</summary>
        public Dictionary<string, object> Data = new Dictionary<string, object>();

        public float Float(string key, float fallback = 0f)
        {
            object v;
            return Data.TryGetValue(key, out v) && v is double ? (float)(double)v : fallback;
        }

        public string String(string key, string fallback = "")
        {
            object v;
            return Data.TryGetValue(key, out v) && v is string ? (string)v : fallback;
        }
    }

    /// <summary>A tracked hand. Landmarks are normalised 0..1 (x right, y DOWN, z depth); index 8 = index fingertip, 4 = thumb tip.</summary>
    public class HCIHand
    {
        public string Handedness = "";   // "Left" or "Right"
        public float Score;
        public Vector3[] Landmarks = new Vector3[0];

        /// <summary>Landmark i with y flipped, so (0,0) is bottom-left like a Unity viewport.</summary>
        public Vector3 Landmark(int i) { var p = Landmarks[i]; return new Vector3(p.x, 1f - p.y, p.z); }
    }

    public class HCIObject
    {
        public string Label = "";
        public float Score;
        public Rect Box;                 // pixels of the camera frame (x, y from the top-left)
    }

    /// <summary>One per-frame landmark message.</summary>
    public class HCIFrame
    {
        public int Frame, Width, Height;
        public string Pinch = "";
        public bool Paused;
        public bool HasCursor;
        public Vector2 Cursor;           // screen pixels of the computer running the bridge
        public List<HCIHand> Hands = new List<HCIHand>();
        public List<Vector3[]> Poses = new List<Vector3[]>();   // 33 body landmarks, 0..1
        public List<HCIObject> Objects = new List<HCIObject>();
    }

    [AddComponentMenu("open-ai-hci/OpenAIHCI Receiver")]
    public class OpenAIHCIReceiver : MonoBehaviour
    {
        [Tooltip("Address of the bridge. Keep 127.0.0.1 when Unity runs on the same computer.")]
        public string url = "ws://127.0.0.1:8765";
        [Tooltip("Access token, if the bridge was started with one (--ws-token / websocket.token). Leave empty otherwise.")]
        public string accessToken = "";
        public bool connectOnStart = true;
        [Tooltip("Seconds to wait before reconnecting after the connection drops. 0 = do not reconnect.")]
        public float reconnectSeconds = 2f;
        [Tooltip("Limit to these events (empty = everything the bridge forwards), e.g. pinch_start, zoom.")]
        public string[] eventFilter = new string[0];
        [Tooltip("Log every event to the Unity console.")]
        public bool logEvents;

        public event Action<HCIEvent> EventReceived;
        public event Action<HCIFrame> FrameReceived;
        public event Action<bool> ConnectionChanged;

        public bool Connected { get; private set; }
        public string BridgeVersion { get; private set; } = "";
        public HCIFrame LatestFrame { get; private set; }

        readonly ConcurrentQueue<string> _inbox = new ConcurrentQueue<string>();
        readonly ConcurrentQueue<bool> _status = new ConcurrentQueue<bool>();
        CancellationTokenSource _cts;
        ClientWebSocket _socket;
        float _retryAt = -1f;

        void Start() { if (connectOnStart) Connect(); }

        void OnDestroy() { Disconnect(); }

        void OnApplicationQuit() { Disconnect(); }

        public void Connect()
        {
            Disconnect();
            _cts = new CancellationTokenSource();
            _ = RunAsync(_cts.Token);
        }

        public void Disconnect()
        {
            _retryAt = -1f;
            var cts = _cts; _cts = null;
            var socket = _socket; _socket = null;
            if (cts != null) cts.Cancel();
            if (socket != null)
            {
                try { socket.Dispose(); } catch (Exception) { /* already closed */ }
            }
        }

        /// <summary>Send {"type":"subscribe","events":[...]} (use "*" for everything).</summary>
        public void Subscribe(params string[] events)
        {
            var sb = new StringBuilder("{\"type\":\"subscribe\",\"events\":[");
            for (int i = 0; i < events.Length; i++)
            {
                if (i > 0) sb.Append(',');
                sb.Append('"').Append(events[i].Replace("\\", "\\\\").Replace("\"", "\\\"")).Append('"');
            }
            sb.Append("]}");
            _ = SendAsync(sb.ToString());
        }

        static string JsonString(string value)
        {
            return "\"" + value.Replace("\\", "\\\\").Replace("\"", "\\\"") + "\"";
        }

        async Task SendAsync(string text)
        {
            var socket = _socket;
            if (socket == null || socket.State != WebSocketState.Open) return;
            try
            {
                var bytes = Encoding.UTF8.GetBytes(text);
                await socket.SendAsync(new ArraySegment<byte>(bytes), WebSocketMessageType.Text, true, CancellationToken.None);
            }
            catch (Exception) { /* the receive loop reports the disconnect */ }
        }

        async Task RunAsync(CancellationToken token)
        {
            var socket = new ClientWebSocket();
            _socket = socket;
            try
            {
                await socket.ConnectAsync(new Uri(url), token);
                _status.Enqueue(true);
                if (!string.IsNullOrEmpty(accessToken))
                    await SendAsync("{\"type\":\"auth\",\"token\":" + JsonString(accessToken) + "}"); // must be the first message, awaited so sends never overlap
                if (eventFilter != null && eventFilter.Length > 0) Subscribe(eventFilter);
                var buffer = new byte[64 * 1024];
                var message = new StringBuilder();
                while (!token.IsCancellationRequested && socket.State == WebSocketState.Open)
                {
                    var result = await socket.ReceiveAsync(new ArraySegment<byte>(buffer), token);
                    if (result.MessageType == WebSocketMessageType.Close) break;
                    message.Append(Encoding.UTF8.GetString(buffer, 0, result.Count));
                    if (result.EndOfMessage)
                    {
                        _inbox.Enqueue(message.ToString());
                        message.Length = 0;
                    }
                }
            }
            catch (Exception) when (token.IsCancellationRequested) { /* shutting down */ }
            catch (Exception e)
            {
                Debug.LogWarning("[open-ai-hci] " + e.GetType().Name + ": " + e.Message +
                                 " (is `open-ai-hci run --websocket` running?)");
            }
            finally
            {
                try { socket.Dispose(); } catch (Exception) { /* ignore */ }
                _status.Enqueue(false);
            }
        }

        void Update()
        {
            bool state;
            while (_status.TryDequeue(out state))
            {
                Connected = state;
                if (ConnectionChanged != null) ConnectionChanged(state);
                if (!state && reconnectSeconds > 0f && _cts != null && !_cts.IsCancellationRequested)
                    _retryAt = Time.unscaledTime + reconnectSeconds;
            }
            if (_retryAt > 0f && Time.unscaledTime >= _retryAt) { _retryAt = -1f; Connect(); }

            // Frames can arrive faster than Update runs: handle every event, but only the newest frame.
            string json;
            string newestFrame = null;
            while (_inbox.TryDequeue(out json))
            {
                if (json.Contains("\"type\":\"frame\"")) { newestFrame = json; continue; }
                Handle(json);
            }
            if (newestFrame != null) Handle(newestFrame);
        }

        void Handle(string json)
        {
            var root = MiniJson.Parse(json) as Dictionary<string, object>;
            if (root == null) return;
            switch (MiniJson.Str(root, "type"))
            {
                case "hello":
                    BridgeVersion = MiniJson.Str(root, "version");
                    break;
                case "event":
                    var e = new HCIEvent
                    {
                        Name = MiniJson.Str(root, "name"),
                        Timestamp = MiniJson.Num(root, "timestamp"),
                        FrameIndex = (int)MiniJson.Num(root, "frame"),
                        Source = MiniJson.Str(root, "source"),
                    };
                    var data = root.ContainsKey("data") ? root["data"] as Dictionary<string, object> : null;
                    if (data != null) e.Data = data;
                    if (logEvents) Debug.Log("[open-ai-hci] " + e.Name);
                    if (EventReceived != null) EventReceived(e);
                    break;
                case "frame":
                    LatestFrame = ParseFrame(root);
                    if (FrameReceived != null) FrameReceived(LatestFrame);
                    break;
            }
        }

        static HCIFrame ParseFrame(Dictionary<string, object> m)
        {
            var f = new HCIFrame
            {
                Frame = (int)MiniJson.Num(m, "frame"),
                Width = (int)MiniJson.Num(m, "width"),
                Height = (int)MiniJson.Num(m, "height"),
                Pinch = MiniJson.Str(m, "pinch"),
                Paused = m.ContainsKey("paused") && m["paused"] is bool && (bool)m["paused"],
            };
            var cursor = m.ContainsKey("cursor") ? m["cursor"] as Dictionary<string, object> : null;
            if (cursor != null) { f.HasCursor = true; f.Cursor = new Vector2((float)MiniJson.Num(cursor, "x"), (float)MiniJson.Num(cursor, "y")); }
            var hands = m.ContainsKey("hands") ? m["hands"] as List<object> : null;
            if (hands != null)
                foreach (var h in hands)
                {
                    var hd = h as Dictionary<string, object>;
                    if (hd == null) continue;
                    f.Hands.Add(new HCIHand { Handedness = MiniJson.Str(hd, "handedness"), Score = (float)MiniJson.Num(hd, "score"), Landmarks = Points(hd, "landmarks") });
                }
            var poses = m.ContainsKey("poses") ? m["poses"] as List<object> : null;
            if (poses != null)
                foreach (var p in poses)
                {
                    var pd = p as Dictionary<string, object>;
                    if (pd != null) f.Poses.Add(Points(pd, "landmarks"));
                }
            var objects = m.ContainsKey("objects") ? m["objects"] as List<object> : null;
            if (objects != null)
                foreach (var o in objects)
                {
                    var od = o as Dictionary<string, object>;
                    var box = od != null && od.ContainsKey("bbox") ? od["bbox"] as List<object> : null;
                    if (od == null || box == null || box.Count < 4) continue;
                    f.Objects.Add(new HCIObject
                    {
                        Label = MiniJson.Str(od, "label"),
                        Score = (float)MiniJson.Num(od, "score"),
                        Box = new Rect((float)(double)box[0], (float)(double)box[1], (float)(double)box[2], (float)(double)box[3]),
                    });
                }
            return f;
        }

        static Vector3[] Points(Dictionary<string, object> d, string key)
        {
            var list = d.ContainsKey(key) ? d[key] as List<object> : null;
            if (list == null) return new Vector3[0];
            var pts = new Vector3[list.Count];
            for (int i = 0; i < pts.Length; i++)
            {
                var xyz = list[i] as List<object>;
                if (xyz != null && xyz.Count >= 2)
                    pts[i] = new Vector3((float)(double)xyz[0], (float)(double)xyz[1], xyz.Count > 2 ? (float)(double)xyz[2] : 0f);
            }
            return pts;
        }
    }

    /// <summary>Minimal JSON reader: objects -> Dictionary, arrays -> List, numbers -> double, plus string / bool / null.</summary>
    internal static class MiniJson
    {
        public static string Str(Dictionary<string, object> d, string key)
        {
            object v;
            return d.TryGetValue(key, out v) && v is string ? (string)v : "";
        }

        public static double Num(Dictionary<string, object> d, string key)
        {
            object v;
            return d.TryGetValue(key, out v) && v is double ? (double)v : 0.0;
        }

        public static object Parse(string json)
        {
            int i = 0;
            try { return Value(json, ref i); }
            catch (Exception) { return null; }   // malformed message: ignore it
        }

        static void Skip(string s, ref int i) { while (i < s.Length && char.IsWhiteSpace(s[i])) i++; }

        static object Value(string s, ref int i)
        {
            Skip(s, ref i);
            char c = s[i];
            if (c == '{')
            {
                var d = new Dictionary<string, object>();
                i++; Skip(s, ref i);
                if (s[i] == '}') { i++; return d; }
                while (true)
                {
                    Skip(s, ref i);
                    string key = Text(s, ref i);
                    Skip(s, ref i); i++;                       // ':'
                    d[key] = Value(s, ref i);
                    Skip(s, ref i);
                    if (s[i++] == '}') return d;               // else it was ','
                }
            }
            if (c == '[')
            {
                var l = new List<object>();
                i++; Skip(s, ref i);
                if (s[i] == ']') { i++; return l; }
                while (true)
                {
                    l.Add(Value(s, ref i));
                    Skip(s, ref i);
                    if (s[i++] == ']') return l;
                }
            }
            if (c == '"') return Text(s, ref i);
            if (string.CompareOrdinal(s, i, "true", 0, 4) == 0) { i += 4; return true; }
            if (string.CompareOrdinal(s, i, "false", 0, 5) == 0) { i += 5; return false; }
            if (string.CompareOrdinal(s, i, "null", 0, 4) == 0) { i += 4; return null; }
            int start = i;
            while (i < s.Length && "+-0123456789.eE".IndexOf(s[i]) >= 0) i++;
            return double.Parse(s.Substring(start, i - start), CultureInfo.InvariantCulture);
        }

        static string Text(string s, ref int i)
        {
            var sb = new StringBuilder();
            i++;                                               // opening quote
            while (s[i] != '"')
            {
                char c = s[i++];
                if (c != '\\') { sb.Append(c); continue; }
                char e = s[i++];
                switch (e)
                {
                    case 'n': sb.Append('\n'); break;
                    case 't': sb.Append('\t'); break;
                    case 'r': sb.Append('\r'); break;
                    case 'b': sb.Append('\b'); break;
                    case 'f': sb.Append('\f'); break;
                    case 'u': sb.Append((char)Convert.ToInt32(s.Substring(i, 4), 16)); i += 4; break;
                    default: sb.Append(e); break;              // \" \\ \/
                }
            }
            i++;                                               // closing quote
            return sb.ToString();
        }
    }
}
