package com.makia.studio;

import com.sun.net.httpserver.HttpsConfigurator;
import com.sun.net.httpserver.HttpsExchange;
import com.sun.net.httpserver.HttpsServer;
import org.json.JSONObject;

import javax.net.ssl.KeyManagerFactory;
import javax.net.ssl.SSLContext;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.KeyStore;
import java.util.Arrays;
import java.util.concurrent.atomic.AtomicInteger;

public final class StudioApiTest {
    private static final String TOKEN = "only-a-local-test-token-not-production";
    private static final byte[] VIDEO = new byte[]{0, 1, 2, 3, 4, 5, 78, 90};
    private static final String HANDLE = "76543210765432107654321076543210.mp4";
    private static final String TASK = "edit_test_0001";

    public static void main(String[] args) throws Exception {
        Path store = Path.of(args[0]);
        char[] password = "temporarytest".toCharArray();
        System.setProperty("javax.net.ssl.trustStore", store.toString());
        System.setProperty("javax.net.ssl.trustStorePassword", new String(password));
        System.setProperty("javax.net.ssl.trustStoreType", "PKCS12");
        KeyStore ks = KeyStore.getInstance("PKCS12");
        try (var in = Files.newInputStream(store)) { ks.load(in, password); }
        KeyManagerFactory km = KeyManagerFactory.getInstance(KeyManagerFactory.getDefaultAlgorithm());
        km.init(ks, password);
        SSLContext tls = SSLContext.getInstance("TLS");
        tls.init(km.getKeyManagers(), null, null);

        HttpsServer h = HttpsServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        h.setHttpsConfigurator(new HttpsConfigurator(tls));
        AtomicInteger hit = new AtomicInteger();
        AtomicInteger redirectTarget = new AtomicInteger();
        h.createContext("/api/health", x -> {
            if (!auth(x)) return;
            if (x.getLocalAddress().getPort() < 1) throw new AssertionError();
            json(x, "{\"status\":\"ok\",\"service\":\"videostudio-ai\",\"remote_editing\":true,\"remote_api_version\":1,\"max_upload_bytes\":100,\"control_api_version\":1,\"assistant_ready\":true,\"capabilities\":[\"assistant\",\"model_catalog\",\"model_install\",\"compression_presets\"]}");
        });
        h.createContext("/api/upload", x -> {
            if (!auth(x)) return;
            byte[] raw = x.getRequestBody().readAllBytes();
            String body = new String(raw, StandardCharsets.ISO_8859_1);
            assert "POST".equals(x.getRequestMethod());
            assert x.getRequestHeaders().getFirst("Content-Type").startsWith("multipart/form-data; boundary=");
            assert body.contains("name=\"file\"; filename=\"clip.mp4\"");
            assert body.contains(new String(VIDEO, StandardCharsets.ISO_8859_1));
            hit.incrementAndGet();
            json(x, "{\"status\":\"success\",\"file_path\":\"" + HANDLE + "\"}");
        });
        h.createContext("/api/edit/export", x -> {
            if (!auth(x)) return;
            JSONObject edit = new JSONObject(new String(x.getRequestBody().readAllBytes(), StandardCharsets.UTF_8));
            assert "POST".equals(x.getRequestMethod());
            assert HANDLE.equals(edit.getString("video_path"));
            assert edit.getDouble("trim_start") == 0.25 && edit.getDouble("trim_end") == 2.3;
            assert edit.getBoolean("mute") && edit.getDouble("speed") == 1.5 && edit.getInt("rotate") == 90;
            assert edit.optString("compression").equals("compact");
            hit.incrementAndGet();
            json(x, "{\"task_id\":\"" + TASK + "\"}");
        });
        h.createContext("/api/tasks/" + TASK, x -> {
            if (!auth(x)) return;
            hit.incrementAndGet();
            json(x, "{\"done\":true,\"percent\":100,\"output_path\":\"" + HANDLE + "\",\"size_bytes\":8}");
        });
        h.createContext("/api/tasks/redirect", x -> {
            if (!auth(x)) return;
            x.getResponseHeaders().set("Location", "https://localhost:" + h.getAddress().getPort() + "/redirect-target");
            x.sendResponseHeaders(307, -1); x.close();
        });
        h.createContext("/redirect-target", x -> {
            redirectTarget.incrementAndGet();
            x.sendResponseHeaders(500, -1); x.close();
        });
        h.createContext("/api/media/stream", x -> {
            if (!auth(x)) return;
            assert ("path=" + HANDLE).equals(x.getRequestURI().getRawQuery());
            hit.incrementAndGet();
            x.getResponseHeaders().set("Content-Type", "video/mp4");
            x.sendResponseHeaders(200, VIDEO.length);
            try (var out = x.getResponseBody()) { out.write(VIDEO); }
            catch (IOException ignored) { /* A negative test may close at the headers. */ }
        });
        h.createContext("/api/mobile/v1/models", x -> {
            if (!auth(x)) return;
            if ("POST".equals(x.getRequestMethod())) {
                assert x.getRequestURI().getPath().equals("/api/mobile/v1/models/fixture/install");
                assert new JSONObject(new String(x.getRequestBody().readAllBytes(), StandardCharsets.UTF_8)).length() == 0;
                json(x, "{\"id\":\"fixture\",\"status\":\"downloading\"}"); return;
            }
            json(x, "{\"models\":[{\"id\":\"fixture\",\"label\":\"Test model\",\"status\":\"ready\",\"detail\":\"Fixture\"},{\"id\":\"../escape\",\"status\":\"ready\"}]}");
        });
        h.createContext("/api/mobile/v1/chat", x -> {
            if (!auth(x)) return;
            JSONObject q = new JSONObject(new String(x.getRequestBody().readAllBytes(), StandardCharsets.UTF_8));
            assert q.length() == 7 && q.getString("message").equals("Tighten the clip.");
            assert q.getDouble("duration_seconds") == 3.0 && q.getDouble("trim_end") == 2.3;
            json(x, "{\"reply\":\"Try a shorter version.\",\"action\":{\"type\":\"edit\",\"trim_start\":0.5,\"trim_end\":1.75,\"speed\":1,\"rotate\":0,\"mute\":false}}");
        });
        h.createContext("/api/mobile/v1/auto", x -> {
            if (!auth(x)) return;
            String route = x.getRequestURI().getPath().substring("/api/mobile/v1/auto/".length());
            String job = "aabbccddeeff00112233445566778899";
            if ("options".equals(route)) {
                assert "GET".equals(x.getRequestMethod());
                json(x, "{\"schema\":1,\"controls\":[]}"); return;
            }
            if ("prepare".equals(route)) {
                assert "POST".equals(x.getRequestMethod());
                JSONObject body = new JSONObject(new String(x.getRequestBody().readAllBytes(), StandardCharsets.UTF_8));
                assert HANDLE.equals(body.getString("video_path"));
                assert body.getJSONObject("options").getBoolean("captions");
                json(x, autoStatus(job, "prepared", false, false)); return;
            }
            assert route.startsWith(job);
            String suffix = route.substring(job.length());
            if ("/review".equals(suffix)) {
                assert "GET".equals(x.getRequestMethod());
                json(x, "{\"job_id\":\"" + job + "\",\"captions\":[{\"text\":\"Fixture words\",\"start\":0.0,\"end\":1.0}],\"preview_asset\":\"preview\"}");
                return;
            }
            if ("/assets/preview".equals(suffix) || "/assets/output".equals(suffix)) {
                assert "GET".equals(x.getRequestMethod());
                x.getResponseHeaders().set("Content-Type", "video/mp4");
                x.sendResponseHeaders(200, VIDEO.length);
                try (var out = x.getResponseBody()) { out.write(VIDEO); }
                return;
            }
            if (suffix.isEmpty()) {
                if ("DELETE".equals(x.getRequestMethod())) { x.sendResponseHeaders(204, -1); x.close(); return; }
                assert "GET".equals(x.getRequestMethod());
                json(x, autoStatus(job, "review_ready", true, true)); return;
            }
            assert "POST".equals(x.getRequestMethod());
            assert "{}".equals(new String(x.getRequestBody().readAllBytes(), StandardCharsets.UTF_8));
            if ("/start".equals(suffix) || "/retry".equals(suffix)) json(x, autoStatus(job, "queued", false, false));
            else if ("/cancel".equals(suffix)) json(x, autoStatus(job, "cancelled", false, false));
            else if ("/export".equals(suffix)) json(x, autoStatus(job, "completed", true, false));
            else throw new AssertionError("Unknown action");
        });
        h.start();
        try {
            Endpoint endpoint = new Endpoint("https://localhost:" + h.getAddress().getPort());
            StudioApi api = new StudioApi(endpoint, TOKEN);
            assert api.health().getLong("max_upload_bytes") == 100;
            StudioApi.Control control = StudioApi.Control.from(api.health());
            assert control.ready() && control.assistant() && control.install() && control.models() && control.compression();
            assert !StudioApi.Control.from(new JSONObject().put("assistant_ready", true)).ready();
            assert api.models().size() == 1 && "fixture".equals(api.models().get(0).id());
            api.installModel("fixture");
            rejected(() -> api.installModel("../private"), "invalid model ID");
            StudioApi.Edit edit = new StudioApi.Edit(250, 2300, 1.5f, 90, true);
            StudioApi.Chat chat = api.chat("Tighten the clip.", 3000, edit);
            assert chat.reply().equals("Try a shorter version.");
            assert chat.proposal().equals(new StudioApi.Edit(500, 1750, 1, 0, false));
            assert StudioApi.parseEdit(new JSONObject().put("type", "delete"), 3000) == null;
            assert StudioApi.parseEdit(new JSONObject().put("type", "edit").put("trim_start", 0)
                    .put("trim_end", 3.1).put("speed", 1).put("rotate", 0).put("mute", false), 3000) == null;
            rejected(() -> new StudioApi(endpoint, "an-invalid-token").health(), "pairing token");
            rejected(() -> api.upload(new ByteArrayInputStream(VIDEO), "mp4", VIDEO.length, 1, null), "larger");
            String handle = api.upload(new ByteArrayInputStream(VIDEO), "mp4", VIDEO.length, 100, null).getString("file_path");
            rejected(() -> api.export(handle, 250, 2300, true, 1.5f, 90, "unlisted"), "Unsupported");
            rejected(() -> api.export("../private.mp4", 250, 2300, true, 1.5f, 90), "invalid media reference");
            String job = api.export(handle, 250, 2300, true, 1.5f, 90, "compact").getString("task_id");
            JSONObject result = api.task(job);
            assert result.getBoolean("done");
            ByteArrayOutputStream out = new ByteArrayOutputStream();
            long bytes = api.download(result.getString("output_path"), out, result.getLong("size_bytes"), 20, null);
            assert bytes == 8 && Arrays.equals(VIDEO, out.toByteArray());
            assert hit.get() == 4;
            rejected(() -> api.download(handle, new ByteArrayOutputStream(), 8, 3, null), "space or app limit");
            rejected(() -> api.download(handle, new ByteArrayOutputStream(), 7, 20, null), "does not match");
            rejected(() -> api.task("redirect"), "Redirect blocked");
            assert redirectTarget.get() == 0;
            StudioApi.AutoJob prepare = api.prepareAuto(handle, new JSONObject().put("captions", true));
            assert prepare.status().equals("prepared") && !prepare.canExport();
            assert api.autoOptions().getInt("schema") == 1;
            assert api.autoAction(prepare.id(), "start").processing();
            assert api.autoAction(prepare.id(), "cancel").status().equals("cancelled");
            assert api.autoAction(prepare.id(), "retry").processing();
            assert api.autoState(prepare.id()).canReview();
            assert api.autoReview(prepare.id()).getJSONArray("captions").length() == 1;
            rejected(() -> api.autoAsset(prepare.id(), "../output", new ByteArrayOutputStream(), -1, 10, null), "Invalid Studio");
            ByteArrayOutputStream preview = new ByteArrayOutputStream();
            assert api.autoAsset(prepare.id(), "preview", preview, -1, 10, null) == 8;
            assert Arrays.equals(VIDEO, preview.toByteArray());
            assert api.autoAction(prepare.id(), "export").output().equals("output");
            assert api.autoAsset(prepare.id(), "output", new ByteArrayOutputStream(), -1, 10, null) == 8;
            rejected(() -> api.autoState("../other"), "invalid Auto Edit reference");
            api.discardAuto(prepare.id());
            api.cancel();
            rejected(api::health, "Operation stopped");
            System.out.println("HTTPS pairing, edit JSON, upload, job, download limits, and redirect protections passed");
        } finally { h.stop(0); }
    }

    private static String autoStatus(String id, String status, boolean review, boolean export) {
        return "{\"job_id\":\"" + id + "\",\"status\":\"" + status + "\",\"progress\":10,\"can_review\":" + review +
                ",\"can_export\":" + export + ("completed".equals(status) ? ",\"output_asset\":\"output\"" : "") + "}";
    }

    private static boolean auth(com.sun.net.httpserver.HttpExchange x) throws IOException {
        if (!(x instanceof HttpsExchange) || !("Bearer " + TOKEN).equals(x.getRequestHeaders().getFirst("Authorization"))) {
            x.sendResponseHeaders(401, -1); x.close(); return false;
        }
        return true;
    }
    private static void json(com.sun.net.httpserver.HttpExchange x, String message) throws IOException {
        byte[] b = message.getBytes(StandardCharsets.UTF_8);
        x.getResponseHeaders().set("Content-Type", "application/json");
        x.sendResponseHeaders(200, b.length);
        try (var out = x.getResponseBody()) { out.write(b); }
    }
    private static void rejected(Call f, String text) throws Exception {
        try { f.run(); throw new AssertionError("unexpectedly accepted"); }
        catch (IOException e) { assert e.getMessage().contains(text) : e; }
    }
    @FunctionalInterface private interface Call { void run() throws Exception; }
}
