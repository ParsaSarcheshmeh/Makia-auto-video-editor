package com.makia.studio;

import java.io.InputStream;
import java.io.OutputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import org.json.JSONObject;

/** Exercise the production transport against a disposable real Studio helper + TLS proxy. */
public final class RealStudioClientCheck {
    public static void main(String[] args) throws Exception {
        if (args.length != 3) throw new IllegalArgumentException("arguments: https-origin synthetic-input.mp4 output.mp4");
        Path input = Path.of(args[1]), output = Path.of(args[2]);
        StudioApi api = new StudioApi(new Endpoint(args[0]), Endpoint.validateToken(System.getenv("STUDIO_TEST_TOKEN")));
        long limit = api.health().getLong("max_upload_bytes");
        String handle;
        try (InputStream in = Files.newInputStream(input)) {
            handle = api.upload(in, "mp4", Files.size(input), limit, null).getString("file_path");
        }
        String id = api.export(handle, 250, 1750, true, 1.5f, 90).getString("task_id");
        for (int i = 0; i < 80; i++) {
            JSONObject info = api.task(id);
            if (info.optBoolean("done")) {
                if (!info.isNull("error") && !info.optString("error", "").isEmpty())
                    throw new IllegalStateException("Studio could not export the synthetic test clip.");
                long size = info.optLong("size_bytes", -1);
                try (OutputStream to = Files.newOutputStream(output)) {
                    long count = api.download(info.getString("output_path"), to, size, StudioApi.MAX_DOWNLOAD, null);
                    if (count <= 0 || size >= 0 && count != size) throw new IllegalStateException("Output size mismatch.");
                    System.out.println("Authenticated native-client render and MP4 download complete: " + count + " bytes.");
                }
                return;
            }
            Thread.sleep(350);
        }
        throw new IllegalStateException("Test render did not finish.");
    }
}
