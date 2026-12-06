package com.makia.studio;

import org.json.JSONObject;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.nio.charset.StandardCharsets;
import java.util.Locale;
import java.util.UUID;

final class StudioApi {
    interface Progress { void accept(long bytes); }
    static final long MAX_DOWNLOAD = 2L * 1024 * 1024 * 1024;

    private final Endpoint endpoint;
    private final String token;
    private final String pin;
    private volatile HttpURLConnection connection;
    private volatile boolean cancelled;

    StudioApi(Endpoint endpoint, String token) { this(endpoint, token, ""); }
    StudioApi(Endpoint endpoint, String token, String pin) {
        this.endpoint = endpoint;
        this.token = token;
        this.pin = pin == null ? "" : pin;
    }

    void cancel() {
        cancelled = true;
        HttpURLConnection old = connection;
        if (old != null) old.disconnect();
    }

    /** Exchanges the pairing token for the studio's session cookie, used once to open the full editor on the phone. */
    String sessionCookie() throws Exception {
        HttpURLConnection c = open("POST", "/pair/session");
        try {
            status(c);
            String value = c.getHeaderField("Set-Cookie");
            if (value == null || !value.startsWith("vs_remote="))
                throw new IOException("This server did not open a studio session.");
            return value;
        } finally { close(c); }
    }

    JSONObject health() throws Exception {
        JSONObject body = request("GET", "/api/health", null);
        if (!"videostudio-ai".equals(body.optString("service")) ||
                !body.optBoolean("remote_editing") || body.optInt("remote_api_version") != 1)
            throw new IOException("This server does not advertise remote editing API v1.");
        return body;
    }

    record Control(boolean assistant, boolean models, boolean install, boolean ready, boolean compression, boolean autoEdit, boolean autoReady) {
        static Control from(JSONObject body) {
            if (!(body.opt("control_api_version") instanceof Number version) || version.doubleValue() != 1)
                return new Control(false, false, false, false, false, false, false);
            org.json.JSONArray capabilities = body.optJSONArray("capabilities");
            boolean assistant = false, models = false, install = false, compression = false, autoEdit = false;
            if (capabilities != null) for (int i = 0; i < Math.min(32, capabilities.length()); i++) {
                String capability = capabilities.optString(i);
                assistant |= "assistant".equals(capability);
                models |= "model_catalog".equals(capability);
                install |= "model_install".equals(capability);
                compression |= "compression_presets".equals(capability);
                autoEdit |= "auto_edit".equals(capability);
            }
            return new Control(assistant, models, install && models,
                    assistant && Boolean.TRUE.equals(body.opt("assistant_ready")), compression, autoEdit,
                    autoEdit && Boolean.TRUE.equals(body.opt("auto_edit_ready")));
        }
    }

    record Model(String id, String label, String status, String detail, long done, long total) {}
    record Edit(long start, long end, float speed, int rotate, boolean mute) {}
    record Chat(String reply, Edit proposal) {}

    java.util.List<Model> models() throws Exception {
        org.json.JSONArray values = request("GET", "/api/mobile/v1/models", null).optJSONArray("models");
        if (values == null || values.length() > 64) throw new IOException("The server returned an invalid model catalog.");
        java.util.ArrayList<Model> result = new java.util.ArrayList<>();
        java.util.HashSet<String> ids = new java.util.HashSet<>();
        for (int i = 0; i < values.length(); i++) {
            JSONObject value = values.optJSONObject(i);
            if (value == null) continue;
            String id = value.optString("id"), state = value.optString("status");
            if (!validModelId(id) || !ids.add(id) || !state.matches("ready|missing|downloading|error")) continue;
            result.add(new Model(id, bounded(value.optString("label", id), 80), state,
                    bounded(value.optString("detail"), 220), Math.max(0, value.optLong("done_bytes", 0)),
                    Math.max(0, value.optLong("total_bytes", 0))));
        }
        return java.util.Collections.unmodifiableList(result);
    }

    void installModel(String id) throws Exception {
        if (!validModelId(id)) throw new IOException("The server returned an invalid model ID.");
        request("POST", "/api/mobile/v1/models/" + id + "/install", new JSONObject());
    }

    Chat chat(String message, long duration, Edit current) throws Exception {
        if (message.isEmpty() || message.length() > 2000)
            throw new IllegalArgumentException("Enter a message of up to 2,000 characters.");
        JSONObject response = request("POST", "/api/mobile/v1/chat", new JSONObject()
                .put("message", message).put("duration_seconds", duration / 1000d)
                .put("trim_start", current.start() / 1000d).put("trim_end", current.end() / 1000d)
                .put("speed", current.speed()).put("rotate", current.rotate()).put("mute", current.mute()));
        String reply = response.optString("reply", "").trim();
        if (reply.isEmpty()) throw new IOException("The server returned an empty assistant reply.");
        return new Chat(bounded(reply, 6000), parseEdit(response.optJSONObject("action"), duration));
    }

    static Edit parseEdit(JSONObject value, long duration) {
        if (value == null || duration <= 0 || !"edit".equals(value.optString("type"))) return null;
        if (!(value.opt("trim_start") instanceof Number start) ||
            !(value.opt("trim_end") instanceof Number end) ||
            !(value.opt("speed") instanceof Number speed) ||
            !(value.opt("rotate") instanceof Number rotate) ||
            !(value.opt("mute") instanceof Boolean mute)) return null;
        double a = start.doubleValue() * 1000d, b = end.doubleValue() * 1000d;
        double step = speed.doubleValue(), turn = rotate.doubleValue();
        if (!Double.isFinite(a) || !Double.isFinite(b) || a < 0 || b > duration + 0.01 ||
                b - a < Math.min(50, duration) - 0.01 ||
                !(step == .5 || step == 1 || step == 1.5 || step == 2) ||
                !(turn == 0 || turn == 90 || turn == 180 || turn == 270)) return null;
        long from = Math.round(a), to = Math.round(b);
        if (from < 0 || to > duration || to - from < Math.min(50, duration)) return null;
        return new Edit(from, to, (float) step, (int) turn, mute);
    }

    static String mediaHandle(String value) throws IOException {
        if (value == null || !value.matches("[0-9a-f]{32}\\.(mp4|mov|m4v|mkv|webm)"))
            throw new IOException("The server returned an invalid media reference.");
        return value;
    }

    private static boolean validModelId(String id) { return id.matches("[a-z0-9][a-z0-9_-]{0,47}"); }
    private static String bounded(String input, int cap) { return input.length() > cap ? input.substring(0, cap) : input; }

    record AutoOptions(String language, boolean captions, boolean tighten, boolean enhance, boolean chapters, boolean images, boolean music) {
        JSONObject json() throws Exception {
            if (!"auto".equals(language) && !"en".equals(language) && !"fa".equals(language))
                throw new IOException("Unsupported Auto Edit language.");
            return new JSONObject().put("language", language).put("captions", captions).put("tighten", tighten)
                    .put("enhance", enhance).put("chapters", chapters).put("images", images).put("music", music);
        }
    }

    record AutoJob(String id, String status, String stage, String message, int progress,
                   boolean canRetry, boolean canReview, boolean canExport, boolean canDiscard, String output) {
        boolean processing() { return "queued".equals(status) || "running".equals(status) || "exporting".equals(status); }
        boolean terminal() { return "completed".equals(status) || "cancelled".equals(status) || "failed".equals(status); }
        boolean reviewing() { return "review_ready".equals(status) || "completed".equals(status); }
        static AutoJob parse(JSONObject value, String expected) throws IOException {
            String raw = value.optString("job_id"), state = value.optString("status");
            String id = checkedIdentifier(raw);
            if ((expected != null && !expected.equals(id)) ||
                !state.matches("prepared|queued|running|cancelled|failed|review_ready|exporting|completed"))
                throw new IOException("The server returned an invalid Auto Edit job.");
            int progress = value.optInt("progress", -1);
            if (progress < -1 || progress > 100) progress = -1;
            String output = value.optString("output_asset", "");
            if (!output.isEmpty()) output = checkedIdentifier(output);
            return new AutoJob(id, state, bounded(value.optString("stage"), 80), bounded(value.optString("message"), 240), progress,
                    value.optBoolean("can_retry"), value.optBoolean("can_review"), value.optBoolean("can_export"), value.optBoolean("can_discard"), output);
        }
    }

    AutoJob prepareAuto(String path, AutoOptions options) throws Exception {
        return prepareAuto(path, options.json());
    }

    AutoJob prepareAuto(String path, JSONObject options) throws Exception {
        JSONObject message = new JSONObject().put("video_path", mediaHandle(path)).put("options", options);
        return AutoJob.parse(request("POST", "/api/mobile/v1/auto/prepare", message), null);
    }

    JSONObject autoOptions() throws Exception { return request("GET", "/api/mobile/v1/auto/options", null); }

    AutoJob autoState(String id) throws Exception {
        String safe = checkedIdentifier(id);
        return AutoJob.parse(request("GET", autoRoute(safe), null), safe);
    }

    AutoJob autoAction(String id, String action) throws Exception {
        if (!"start".equals(action) && !"retry".equals(action) && !"cancel".equals(action) && !"export".equals(action))
            throw new IOException("Unsupported Auto Edit action.");
        String safe = checkedIdentifier(id);
        return AutoJob.parse(request("POST", autoRoute(safe) + "/" + action, new JSONObject()), safe);
    }

    void discardAuto(String id) throws Exception {
        HttpURLConnection request = open("DELETE", autoRoute(id));
        try {
            status(request);
            if (request.getResponseCode() != 204) throw new IOException("Studio did not confirm the discard.");
        } finally { close(request); }
    }

    JSONObject autoReview(String id) throws Exception {
        return request("GET", autoRoute(id) + "/review", null);
    }

    long autoAsset(String id, String asset, OutputStream out, long expected, long cap, Progress progress) throws Exception {
        if (!"preview".equals(asset) && !"output".equals(asset)) throw new IOException("Invalid Studio Auto Edit asset.");
        return downloadRoute(autoRoute(id) + "/assets/" + asset, out, expected, cap, progress);
    }

    private static String autoRoute(String id) throws IOException { return "/api/mobile/v1/auto/" + checkedIdentifier(id); }

    static String checkedIdentifier(String id) throws IOException {
        if (id == null || !id.matches("[A-Za-z0-9][A-Za-z0-9_-]{0,63}"))
            throw new IOException("The server returned an invalid Auto Edit reference.");
        return id;
    }

    JSONObject upload(InputStream input, String extension, long size, long limit, Progress progress)
            throws Exception {
        extension = extension.toLowerCase(Locale.ROOT);
        if (!extension.matches("mp4|mov|mkv|webm|m4v"))
            throw new IOException("The selected format is unsupported. Choose MP4, MOV, M4V, WebM or MKV.");
        if (size > limit) throw new IOException("The clip is larger than this server allows.");
        String boundary = "Makia" + UUID.randomUUID().toString().replace("-", "");
        byte[] opening = ("--" + boundary + "\r\nContent-Disposition: form-data; name=\"file\"; filename=\"clip." +
                extension + "\"\r\nContent-Type: application/octet-stream\r\n\r\n").getBytes(StandardCharsets.UTF_8);
        byte[] closing = ("\r\n--" + boundary + "--\r\n").getBytes(StandardCharsets.UTF_8);
        HttpURLConnection c = open("POST", "/api/upload");
        try {
            c.setDoOutput(true);
            c.setRequestProperty("Content-Type", "multipart/form-data; boundary=" + boundary);
            if (size >= 0) c.setFixedLengthStreamingMode(size + opening.length + closing.length);
            else c.setChunkedStreamingMode(65536);
            try (OutputStream output = c.getOutputStream()) {
                output.write(opening);
                copy(input, output, limit, progress);
                output.write(closing);
            }
            return json(c);
        } finally { close(c); }
    }

    JSONObject export(String path, long start, long end, boolean mute, float speed, int rotate) throws Exception {
        return export(path, start, end, mute, speed, rotate, "");
    }

    JSONObject export(String path, long start, long end, boolean mute, float speed, int rotate, String compression) throws Exception {
        mediaHandle(path);
        JSONObject edit = new JSONObject()
                .put("video_path", path).put("trim_start", start / 1000d).put("trim_end", end / 1000d)
                .put("mute", mute).put("speed", speed).put("rotate", rotate);
        if (!compression.isEmpty()) {
            if (!"balanced".equals(compression) && !"compact".equals(compression))
                throw new IOException("Unsupported Studio output quality.");
            edit.put("compression", compression);
        }
        return request("POST", "/api/edit/export", edit);
    }

    JSONObject task(String id) throws Exception {
        if (!id.matches("[A-Za-z0-9_-]{1,64}")) throw new IOException("The server returned an invalid job ID.");
        return request("GET", "/api/tasks/" + id, null);
    }

    long download(String path, OutputStream out, long expected, long cap, Progress progress) throws Exception {
        mediaHandle(path);
        return downloadRoute("/api/media/stream?path=" + Endpoint.encode(path), out, expected, cap, progress);
    }

    private long downloadRoute(String route, OutputStream out, long expected, long cap, Progress progress) throws Exception {
        HttpURLConnection c = open("GET", route);
        try {
            status(c);
            long len = c.getContentLengthLong();
            if (len > cap) throw new IOException("The downloaded file exceeds the available space or app limit.");
            if (len >= 0 && expected >= 0 && len != expected)
                throw new IOException("The downloaded file size does not match this render.");
            try (InputStream in = c.getInputStream()) {
                long copied = copy(in, out, Math.min(cap, expected > 0 ? expected : MAX_DOWNLOAD), progress);
                if (len >= 0 && len != copied) throw new IOException("The downloaded file is incomplete.");
                return copied;
            }
        } finally { close(c); }
    }

    private JSONObject request(String method, String path, JSONObject body) throws Exception {
        HttpURLConnection c = open(method, path);
        try {
            if (body != null) {
                byte[] bytes = body.toString().getBytes(StandardCharsets.UTF_8);
                c.setDoOutput(true);
                c.setRequestProperty("Content-Type", "application/json; charset=utf-8");
                c.setFixedLengthStreamingMode(bytes.length);
                try (OutputStream out = c.getOutputStream()) { out.write(bytes); }
            }
            return json(c);
        } finally { close(c); }
    }

    private HttpURLConnection open(String method, String path) throws Exception {
        if (cancelled) throw new IOException("Operation stopped.");
        HttpURLConnection c = (HttpURLConnection) endpoint.request(path).toURL().openConnection();
        if (c instanceof javax.net.ssl.HttpsURLConnection https && !pin.isEmpty()) {
            https.setSSLSocketFactory(PinnedTls.socketFactory(pin));
            https.setHostnameVerifier(PinnedTls.hostnameVerifier(pin));
        }
        connection = c;
        if (cancelled) {
            close(c);
            throw new IOException("Operation stopped.");
        }
        c.setConnectTimeout(15000);
        c.setReadTimeout(45000);
        c.setRequestMethod(method);
        c.setInstanceFollowRedirects(false);
        c.setUseCaches(false);
        c.setRequestProperty("Authorization", "Bearer " + token);
        c.setRequestProperty("Accept", (path.startsWith("/api/media/stream") || path.startsWith("/api/mobile/v1/auto/") && path.contains("/assets/")) ? "video/mp4, application/octet-stream" : "application/json");
        return c;
    }

    private void close(HttpURLConnection c) {
        c.disconnect();
        if (connection == c) connection = null;
    }

    private JSONObject json(HttpURLConnection c) throws Exception {
        status(c);
        try (InputStream in = c.getInputStream(); ByteArrayOutputStream out = new ByteArrayOutputStream()) {
            copy(in, out, 1024 * 1024, null);
            return new JSONObject(new String(out.toByteArray(), StandardCharsets.UTF_8));
        }
    }

    private void status(HttpURLConnection c) throws IOException {
        int code = c.getResponseCode();
        if (code >= 200 && code < 300) return;
        if (code == 401 || code == 403) throw new IOException("The server refused this pairing token.");
        if (code == 413) throw new IOException("The clip exceeds the server or proxy upload limit.");
        if (code == 429 || code == 503) throw new IOException("The server is busy. Try again shortly.");
        if (code >= 300 && code < 400) throw new IOException("Redirect blocked. Use the final Studio HTTPS address.");
        throw new StatusFailure(code);
    }

    static final class StatusFailure extends IOException {
        final int code;
        StatusFailure(int code) { super("Studio returned HTTP " + code + "."); this.code = code; }
    }

    private long copy(InputStream from, OutputStream to, long limit, Progress progress) throws IOException {
        byte[] buffer = new byte[65536];
        long total = 0;
        long last = 0;
        int read;
        while (!cancelled && (read = from.read(buffer)) != -1) {
            total += read;
            if (total > limit) throw new IOException("Transfer exceeded the allowed size.");
            to.write(buffer, 0, read);
            long now = System.nanoTime();
            if (progress != null && now - last >= 125_000_000L) {
                progress.accept(total);
                last = now;
            }
        }
        if (cancelled) throw new IOException("Operation stopped.");
        if (progress != null) progress.accept(total);
        return total;
    }
}
