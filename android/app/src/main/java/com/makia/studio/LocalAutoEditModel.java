package com.makia.studio;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.io.InterruptedIOException;
import java.net.Proxy;
import java.net.URL;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.concurrent.TimeUnit;
import javax.net.ssl.HttpsURLConnection;

/** Installs one immutable OpenCV Zoo YuNet model; other/model-provided URLs are unsupported. */
final class LocalAutoEditModel {
    static final String SOURCE = "https://media.githubusercontent.com/media/opencv/opencv_zoo/"
            + "47534e27c9851bb1128ccc0102f1145e27f23f98/models/face_detection_yunet/"
            + "face_detection_yunet_2026may.onnx";
    static final int SIZE = 229_738;
    private static final byte[] SHA256 = parseHex(
            "ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0");
    private static final Object DOWNLOAD_LOCK = new Object();
    private final Path location;

    LocalAutoEditModel(File noBackupDir) {
        this.location = new File(noBackupDir, "makia-yunet-2026may.onnx").toPath();
    }

    boolean isVerified() {
        try {
            loadVerified();
            return true;
        } catch (IOException invalid) {
            return false;
        }
    }

    byte[] loadVerified() throws IOException {
        if (!Files.isRegularFile(location, LinkOption.NOFOLLOW_LINKS)) {
            throw new IOException("Download the on-phone face model first.");
        }
        try (InputStream stream = Files.newInputStream(location, LinkOption.NOFOLLOW_LINKS)) {
            return verify(stream, System.nanoTime() + TimeUnit.SECONDS.toNanos(2));
        }
    }

    void download() throws IOException {
        synchronized (DOWNLOAD_LOCK) {
            long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(30);
            checkRunning(deadline, "Model download");
            if (isVerified()) return;
            HttpsURLConnection connection = (HttpsURLConnection) new URL(SOURCE).openConnection(Proxy.NO_PROXY);
            connection.setInstanceFollowRedirects(false);
            connection.setUseCaches(false);
            connection.setConnectTimeout(5_000);
            connection.setReadTimeout(5_000);
            connection.setRequestProperty("Accept-Encoding", "identity");
            connection.setRequestMethod("GET");
            byte[] contents;
            try {
                if (connection.getResponseCode() != 200)
                    throw new IOException("Couldn't download the face model from its official source.");
                long length = connection.getContentLengthLong();
                String encoding = connection.getContentEncoding();
                if ((length != -1 && length != SIZE)
                        || (encoding != null && !"identity".equalsIgnoreCase(encoding)))
                    throw new IOException("Unexpected face model response.");
                try (InputStream stream = connection.getInputStream()) {
                    contents = verify(stream, deadline);
                }
            } finally {
                connection.disconnect();
            }
            checkRunning(deadline, "Model download");
            Path temporary = location.resolveSibling("makia-yunet-download.tmp");
            Files.deleteIfExists(temporary);
            try {
                Files.write(temporary, contents, StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE);
                Files.move(temporary, location, StandardCopyOption.ATOMIC_MOVE,
                        StandardCopyOption.REPLACE_EXISTING);
            } finally {
                Files.deleteIfExists(temporary);
            }
        }
    }

    static byte[] verify(InputStream stream, long deadline) throws IOException {
        MessageDigest digest;
        try {
            digest = MessageDigest.getInstance("SHA-256");
        } catch (NoSuchAlgorithmException missing) {
            throw new IllegalStateException(missing);
        }
        ByteArrayOutputStream bytes = new ByteArrayOutputStream(SIZE);
        byte[] block = new byte[8192];
        while (true) {
            checkRunning(deadline, "Model verification");
            int count = stream.read(block, 0, Math.min(block.length, SIZE - bytes.size() + 1));
            if (count == -1) break;
            if (count == 0 || count > SIZE - bytes.size())
                throw new IOException("The face model exceeded its verified size.");
            digest.update(block, 0, count);
            bytes.write(block, 0, count);
        }
        if (bytes.size() != SIZE || !MessageDigest.isEqual(digest.digest(), SHA256))
            throw new IOException("The face model failed integrity verification. Download it again.");
        return bytes.toByteArray();
    }

    static void checkRunning(long deadline, String action) throws InterruptedIOException {
        if (Thread.currentThread().isInterrupted())
            throw new InterruptedIOException(action + " was cancelled.");
        if (System.nanoTime() - deadline >= 0)
            throw new InterruptedIOException(action + " timed out.");
    }

    private static byte[] parseHex(String text) {
        byte[] out = new byte[text.length() / 2];
        for (int i = 0; i < out.length; i++)
            out[i] = (byte) Integer.parseInt(text.substring(i * 2, i * 2 + 2), 16);
        return out;
    }
}
