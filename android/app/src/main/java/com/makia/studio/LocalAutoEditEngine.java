package com.makia.studio;

import android.content.Context;
import android.graphics.Bitmap;
import android.media.MediaMetadataRetriever;
import android.net.Uri;
import android.os.Build;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OnnxValue;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.concurrent.TimeUnit;

/** Opt-in, offline face-visible trim suggestions. All methods are worker-thread only. */
public final class LocalAutoEditEngine {
    private static final int EDGE = 320;
    private static final int PIXELS = EDGE * EDGE;
    private static final int FRAME_LIMIT = 24;
    private static final long DURATION_LIMIT_MS = 20 * 60 * 1000;
    private static final long HIGHLIGHT_MS = 8_000;
    private static final float FACE_MIN = 0.60f;
    private static final long[] INPUT_SHAPE = {1, 3, EDGE, EDGE};
    private static final int[] STRIDES = {8, 16, 32};
    private static final Set<String> SCORE_OUTPUTS = Collections.unmodifiableSet(new HashSet<>(
            Arrays.asList("cls_8", "obj_8", "cls_16", "obj_16", "cls_32", "obj_32")));
    private final Context context;
    private final LocalAutoEditModel model;

    public LocalAutoEditEngine(Context context) {
        this.context = context.getApplicationContext();
        this.model = new LocalAutoEditModel(this.context.getNoBackupFilesDir());
    }

    public boolean hasModel() {
        return model.isVerified();
    }

    public void downloadModel() throws IOException {
        model.download();
    }

    public record Suggestion(long startMs, long endMs) {}
    record Sample(long timeMs, float confidence) {}

    public Suggestion suggest(Uri source) throws IOException {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.O_MR1)
            throw new IOException("On-phone editing requires Android 8.1 or newer.");
        if (source == null || !"content".equals(source.getScheme()))
            throw new IOException("Choose a video from Android's file picker.");
        long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(45);
        byte[] weights = model.loadVerified();
        MediaMetadataRetriever video = new MediaMetadataRetriever();
        try (OrtSession.SessionOptions options = new OrtSession.SessionOptions()) {
            video.setDataSource(context, source);
            long duration = metadataLong(video, MediaMetadataRetriever.METADATA_KEY_DURATION);
            long width = metadataLong(video, MediaMetadataRetriever.METADATA_KEY_VIDEO_WIDTH);
            long height = metadataLong(video, MediaMetadataRetriever.METADATA_KEY_VIDEO_HEIGHT);
            if (duration < 500 || duration > DURATION_LIMIT_MS || width < 1 || height < 1
                    || width > 4096 || height > 4096 || width * height > 4096L * 2160)
                throw new IOException("Choose a video between 0.5 seconds and 20 minutes, up to 4K.");
            options.setIntraOpNumThreads(2);
            options.setInterOpNumThreads(1);
            options.addConfigEntry("session.intra_op.allow_spinning", "0");
            OrtEnvironment runtime = OrtEnvironment.getEnvironment();
            try (OrtSession session = runtime.createSession(weights, options)) {
                int count = (int) Math.min(FRAME_LIMIT, Math.max(2, (duration + 499) / 500));
                List<Sample> samples = new ArrayList<>(count);
                int[] pixels = new int[PIXELS];
                FloatBuffer input = ByteBuffer.allocateDirect(PIXELS * 3 * Float.BYTES)
                        .order(ByteOrder.nativeOrder()).asFloatBuffer();
                for (int i = 0; i < count; i++) {
                    LocalAutoEditModel.checkRunning(deadline, "On-phone analysis");
                    long time = duration * (2L * i + 1) / (2L * count);
                    Bitmap frame = video.getScaledFrameAtTime(time * 1_000L,
                            MediaMetadataRetriever.OPTION_CLOSEST, EDGE, EDGE);
                    if (frame == null) continue;
                    try {
                        int w = frame.getWidth();
                        int h = frame.getHeight();
                        if (w > EDGE || h > EDGE) throw new IOException("Decoder returned an oversized frame.");
                        frame.getPixels(pixels, 0, w, 0, 0, w, h);
                        fillInput(input, pixels, w, h);
                        try (OnnxTensor tensor = OnnxTensor.createTensor(runtime, input, INPUT_SHAPE)) {
                            samples.add(new Sample(time, confidence(session, tensor)));
                        }
                    } finally {
                        frame.recycle();
                    }
                }
                LocalAutoEditModel.checkRunning(deadline, "On-phone analysis");
                return choose(duration, samples);
            }
        } catch (OrtException | LinkageError failure) {
            throw new IOException("The verified face model cannot run on this phone.", failure);
        } catch (IllegalArgumentException | SecurityException failure) {
            throw new IOException("Android couldn't read the selected video.", failure);
        } finally {
            try {
                video.release(); // close() itself is unavailable on Android 8.1.
            } catch (IOException ignored) { /* do not obscure the result or original failure */ }
        }
    }

    static void fillInput(FloatBuffer input, int[] rgb, int width, int height) {
        // YuNet uses unnormalized BGR in CHW order; pad to a multiple of 32.
        // Keep the decoder's aspect ratio instead of stretching non-square clips.
        if (width != EDGE || height != EDGE) {
            for (int i = 0; i < input.capacity(); i++) input.put(i, 0f);
        }
        int left = (EDGE - width) / 2, top = (EDGE - height) / 2;
        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                int rgbPixel = rgb[y * width + x];
                int target = (top + y) * EDGE + left + x;
                input.put(target, rgbPixel & 255);
                input.put(PIXELS + target, (rgbPixel >> 8) & 255);
                input.put(2 * PIXELS + target, (rgbPixel >> 16) & 255);
            }
        }
        input.rewind();
    }

    static float confidence(OrtSession session, OnnxTensor tensor) throws OrtException, IOException {
        float best = 0f;
        try (OrtSession.Result results = session.run(Collections.singletonMap("input", tensor), SCORE_OUTPUTS)) {
            for (int stride : STRIDES) {
                int cells = (EDGE / stride) * (EDGE / stride);
                FloatBuffer cls = scoreOutput(results, "cls_" + stride, cells);
                FloatBuffer obj = scoreOutput(results, "obj_" + stride, cells);
                for (int i = 0; i < cells; i++) {
                    float a = cls.get(), b = obj.get();
                    if (!Float.isFinite(a) || !Float.isFinite(b))
                        throw new IOException("The face model returned an invalid score.");
                    // Same fusion as OpenCV's FaceDetectorYN. We need one confidence, not identities.
                    float product = Math.max(0f, Math.min(1f, a)) * Math.max(0f, Math.min(1f, b));
                    best = Math.max(best, product);
                }
            }
        }
        return (float) Math.sqrt(best);
    }

    private static FloatBuffer scoreOutput(OrtSession.Result results, String name, int expected)
            throws IOException {
        OnnxValue value = results.get(name).orElse(null);
        if (!(value instanceof OnnxTensor tensor))
            throw new IOException("The face model output is incompatible.");
        FloatBuffer scores = tensor.getFloatBuffer();
        if (scores == null || scores.remaining() != expected)
            throw new IOException("The face model returned an unexpected score shape.");
        return scores;
    }

    static Suggestion choose(long durationMs, List<Sample> samples) throws IOException {
        long length = Math.min(durationMs, HIGHLIGHT_MS);
        long bestStart = -1;
        float bestScore = -1;
        for (Sample anchor : samples) {
            if (!Float.isFinite(anchor.confidence()) || anchor.confidence() < FACE_MIN) continue;
            long start = Math.min(durationMs - length, Math.max(0, anchor.timeMs() - length / 2));
            // Reward nearby positive frames; don't reward undecodable frames or guesses.
            float score = 0f;
            for (Sample s : samples) {
                if (s.timeMs() >= start && s.timeMs() < start + length
                        && Float.isFinite(s.confidence()) && s.confidence() >= FACE_MIN)
                    score += s.confidence() - FACE_MIN + 0.15f;
            }
            if (score > bestScore || (score == bestScore && start < bestStart)) {
                bestScore = score;
                bestStart = start;
            }
        }
        if (bestStart < 0) throw new IOException("No face was confidently detected in the sampled frames.");
        return new Suggestion(bestStart, bestStart + length);
    }

    private static long metadataLong(MediaMetadataRetriever video, int key) throws IOException {
        try {
            return Long.parseLong(video.extractMetadata(key));
        } catch (NumberFormatException malformed) {
            throw new IOException("The video has no usable size or duration metadata.", malformed);
        }
    }
}
