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
    private volatile HttpURLConnection connection;
    private volatile boolean cancelled;

    StudioApi(Endpoint endpoint, String token) { this.endpoint = endpoint; this.token = token; }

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
        return request("POST", "/api/edit/export", new JSONObject()
                .put("video_path", path).put("trim_start", start / 1000d).put("trim_end", end / 1000d)
                .put("mute", mute).put("speed", speed).put("rotate", rotate));
    }

    JSONObject task(String id) throws Exception {
        if (!id.matches("[A-Za-z0-9_-]{1,64}")) throw new IOException("The server returned an invalid job ID.");
        return request("GET", "/api/tasks/" + id, null);
    }

    long download(String path, OutputStream out, long expected, long cap, Progress progress) throws Exception {
        HttpURLConnection c = open("GET", "/api/media/stream?path=" + Endpoint.encode(path));
        try {
            status(c);
            long len = c.getContentLengthLong();
            if (len > cap) throw new IOException("The downloaded file exceeds the available space or app limit.");
            if (len >= 0 && expected >= 0 && len != expected)
                throw new IOException("The downloaded file size does not match this render.");
            try (InputStream in = c.getInputStream()) {
                return copy(in, out, Math.min(cap, expected > 0 ? expected : MAX_DOWNLOAD), progress);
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
        c.setRequestProperty("Accept", path.startsWith("/api/media/stream") ? "video/mp4, application/octet-stream" : "application/json");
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
        throw new IOException("Studio returned HTTP " + code + ".");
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
