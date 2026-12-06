package com.makia.studio;

import android.content.ContentResolver;
import android.content.Context;
import android.content.res.AssetFileDescriptor;
import android.media.MediaCodec;
import android.media.MediaExtractor;
import android.media.MediaFormat;
import android.media.MediaMuxer;
import android.net.Uri;
import android.os.Build;

import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.io.InterruptedIOException;
import java.io.OutputStream;
import java.nio.ByteBuffer;
import java.nio.file.Files;
import java.util.concurrent.TimeUnit;

/** Local, keyframe-aligned MP4 stream copy. Never changes the input or opens a network URL. */
public final class LocalTrimExporter {
    private static final long MAX_SPAN_US = 60_000_000L;
    private static final long MAX_SOURCE_US = TimeUnit.MINUTES.toMicros(20);
    private static final long MAX_CAPTURE_PACKET = 12L * 1024 * 1024;
    private static final long MAX_OUTPUT_BYTES = 128L * 1024 * 1024;
    private static final int MAX_PACKETS = 20_000;
    private static final long COPY_TIMEOUT_NS = TimeUnit.SECONDS.toNanos(70);
    private static final Object EXPORT_LOCK = new Object();
    private final Context context;

    public LocalTrimExporter(Context context) {
        this.context = context.getApplicationContext();
    }

    // Source timestamps, in milliseconds. Actual start rounds down/end up for human review.
    public record Plan(long requestedStartMs, long requestedEndMs, long startMs, long endMs) {}
    private record Tracks(int videoIndex, MediaFormat video, int audioIndex, MediaFormat audio,
                          long durationUs, int rotation) {}
    record Range(long startUs, long endUs) {
        Plan plan(long requestedStartMs, long requestedEndMs) {
            return new Plan(requestedStartMs, requestedEndMs, startUs / 1_000, (endUs + 999) / 1_000);
        }
    }

    public Plan plan(Uri source, long requestedStartMs, long requestedEndMs) throws IOException {
        checkSource(source);
        MediaExtractor extractor = new MediaExtractor();
        try (AssetFileDescriptor descriptor = openSource(source)) {
            setSource(extractor, descriptor);
            Tracks tracks = verifyTracks(extractor);
            return inspect(extractor, tracks, requestedStartMs, requestedEndMs)
                    .plan(requestedStartMs, requestedEndMs);
        } catch (RuntimeException failure) {
            throw new IOException("Android couldn't inspect this video for local MP4 export.", failure);
        } finally {
            extractor.release();
        }
    }

    // Destination must be a fresh ACTION_CREATE_DOCUMENT result chosen by the user.
    public Plan export(Uri source, Uri destination, long requestedStartMs, long requestedEndMs)
            throws IOException {
        checkSource(source);
        if (destination == null || !"content".equals(destination.getScheme()) || destination.equals(source))
            throw new IOException("Choose a new MP4 file without replacing the source.");
        long deadline = System.nanoTime() + COPY_TIMEOUT_NS;
        synchronized (EXPORT_LOCK) {
            checkRunning(deadline);
            return exportLocked(source, destination, requestedStartMs, requestedEndMs, deadline);
        }
    }

    private Plan exportLocked(Uri source, Uri destination, long requestedStartMs, long requestedEndMs,
                              long deadline) throws IOException {
        File staged = new File(context.getCacheDir(), "makia-local-export-staging.mp4");
        Files.deleteIfExists(staged.toPath());
        try {
            Plan result = mux(source, requestedStartMs, requestedEndMs, staged, deadline);
            long size = staged.length();
            if (size < 1 || size > MAX_OUTPUT_BYTES)
                throw new IOException("Local MP4 exceeds the on-phone export limit.");
            checkRunning(deadline);
            try (InputStream input = Files.newInputStream(staged.toPath());
                 OutputStream output = context.getContentResolver().openOutputStream(destination, "wt")) {
                if (output == null) throw new IOException("Android couldn't open the selected output file.");
                byte[] bytes = new byte[64 * 1024];
                int n;
                while ((n = input.read(bytes)) != -1) {
                    checkRunning(deadline);
                    output.write(bytes, 0, n);
                }
                checkRunning(deadline);
            } catch (IOException | RuntimeException failure) {
                throw new IOException("The approved destination couldn't be fully saved; remove any incomplete copy.", failure);
            }
            return result;
        } finally {
            // Never delete or alter the source or a document that Android's picker returned.
            try { Files.deleteIfExists(staged.toPath()); } catch (IOException ignored) { /* retried next export */ }
        }
    }

    private Plan mux(Uri source, long requestedStartMs, long requestedEndMs, File output,
                     long deadline) throws IOException {
        MediaExtractor extractor = new MediaExtractor();
        try (AssetFileDescriptor descriptor = openSource(source)) {
            setSource(extractor, descriptor);
            Tracks tracks = verifyTracks(extractor);
            Range range = inspect(extractor, tracks, requestedStartMs, requestedEndMs);
            checkRunning(deadline);
            MediaMuxer mux = new MediaMuxer(output.getAbsolutePath(), MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4);
            try {
                mux.setOrientationHint(tracks.rotation());
                int videoOut = mux.addTrack(tracks.video());
                int audioOut = tracks.audio() == null ? -1 : mux.addTrack(tracks.audio());
                mux.start();
                if (tracks.audioIndex() >= 0) extractor.selectTrack(tracks.audioIndex());
                extractor.seekTo(range.startUs(), MediaExtractor.SEEK_TO_PREVIOUS_SYNC);
                copyTracks(extractor, tracks, range, mux, videoOut, audioOut, deadline);
                mux.stop();
            } finally {
                mux.release();
            }
            return range.plan(requestedStartMs, requestedEndMs);
        } catch (RuntimeException failure) {
            throw new IOException("Android couldn't stream-copy this video to MP4.", failure);
        } finally {
            extractor.release();
        }
    }

    private static void copyTracks(MediaExtractor extractor, Tracks tracks, Range range,
                                   MediaMuxer mux, int videoOut, int audioOut, long deadline)
            throws IOException {
        ByteBuffer packet = ByteBuffer.allocateDirect((int) MAX_CAPTURE_PACKET);
        MediaCodec.BufferInfo info = new MediaCodec.BufferInfo();
        boolean videoSeen = false, audioSeen = false, videoEnd = false;
        boolean audioEnd = audioOut == -1;
        long written = 0, furthestVideoUs = -1, furthestAudioUs = -1;
        int count = 0;
        while (extractor.getSampleTrackIndex() >= 0 && !(videoEnd && audioEnd)) {
            checkRunning(deadline);
            if (++count > MAX_PACKETS) throw new IOException("Too many samples for the on-phone export limit.");
            int track = extractor.getSampleTrackIndex();
            long time = extractor.getSampleTime();
            int flags = extractor.getSampleFlags();
            boolean video = track == tracks.videoIndex();
            boolean sync = (flags & MediaExtractor.SAMPLE_FLAG_SYNC) != 0;
            if (time >= range.endUs()) {
                // At the aligned cut, a video sync sample begins the next GOP. Audio is ordered.
                if (video && sync) videoEnd = true;
                if (!video) audioEnd = true;
            }
            if (time >= range.startUs() && time < range.endUs() && (video ? !videoEnd : !audioEnd)) {
                if ((flags & (MediaExtractor.SAMPLE_FLAG_ENCRYPTED | MediaExtractor.SAMPLE_FLAG_PARTIAL_FRAME)) != 0)
                    throw new IOException("Encrypted or fragmented samples can't be copied on-phone.");
                if (video && !videoSeen && (!sync || time != range.startUs()))
                    throw new IOException("The selected video doesn't start on a decodable keyframe.");
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P && extractor.getSampleSize() > MAX_CAPTURE_PACKET)
                    throw new IOException("A single media sample is too large for on-phone export.");
                packet.clear();
                int n = extractor.readSampleData(packet, 0);
                if (n <= 0 || n > MAX_CAPTURE_PACKET || written + n >= MAX_OUTPUT_BYTES)
                    throw new IOException("Media packet exceeds the on-phone export limit.");
                long relativeUs = time - range.startUs();
                info.set(0, n, relativeUs, video && sync ? MediaCodec.BUFFER_FLAG_KEY_FRAME : 0);
                mux.writeSampleData(video ? videoOut : audioOut, packet, info);
                written += n;
                if (video) {
                    videoSeen = true;
                    furthestVideoUs = Math.max(furthestVideoUs, relativeUs);
                } else {
                    audioSeen = true;
                    furthestAudioUs = Math.max(furthestAudioUs, relativeUs);
                }
            }
            if (!extractor.advance()) break;
        }
        if (!videoSeen || (audioOut >= 0 && !audioSeen))
            throw new IOException("This trim contains no video or doesn't preserve its source AAC audio.");
        long duration = range.endUs() - range.startUs();
        if (duration > furthestVideoUs) {
            info.set(0, 0, duration, MediaCodec.BUFFER_FLAG_END_OF_STREAM);
            packet.clear();
            mux.writeSampleData(videoOut, packet, info);
        }
        if (audioOut >= 0 && duration > furthestAudioUs) {
            info.set(0, 0, duration, MediaCodec.BUFFER_FLAG_END_OF_STREAM);
            packet.clear();
            mux.writeSampleData(audioOut, packet, info);
        }
    }

    private static Range inspect(MediaExtractor extractor, Tracks tracks, long startMs, long endMs)
            throws IOException {
        if (startMs < 0 || endMs <= startMs || endMs > (tracks.durationUs() + 999) / 1_000
                || endMs - startMs > MAX_SPAN_US / 1_000)
            throw new IOException("Choose a valid trim of at most 60 seconds.");
        extractor.selectTrack(tracks.videoIndex());
        extractor.seekTo(startMs * 1_000L, MediaExtractor.SEEK_TO_PREVIOUS_SYNC);
        long start = videoSync(extractor);
        long end;
        if (endMs * 1_000L >= tracks.durationUs()) {
            end = tracks.durationUs();
        } else {
            extractor.seekTo(endMs * 1_000L, MediaExtractor.SEEK_TO_NEXT_SYNC);
            end = videoSync(extractor);
            if (end < endMs * 1_000L) end = tracks.durationUs();
        }
        return alignedRange(startMs, endMs, start, end, tracks.durationUs());
    }

    static Range alignedRange(long requestedStartMs, long requestedEndMs, long keyframeStartUs,
                              long keyframeEndUs, long sourceDurationUs) throws IOException {
        if (keyframeStartUs < 0 || keyframeStartUs > requestedStartMs * 1_000L
                || keyframeEndUs < Math.min(requestedEndMs * 1_000L, sourceDurationUs)
                || keyframeEndUs > sourceDurationUs || keyframeEndUs <= keyframeStartUs
                || keyframeEndUs - keyframeStartUs > MAX_SPAN_US)
            throw new IOException("Keyframe alignment cannot preserve this trim within 60 seconds.");
        return new Range(keyframeStartUs, keyframeEndUs);
    }

    private static long videoSync(MediaExtractor extractor) {
        return (extractor.getSampleFlags() & MediaExtractor.SAMPLE_FLAG_SYNC) != 0
                ? extractor.getSampleTime() : -1;
    }

    private static Tracks verifyTracks(MediaExtractor extractor) throws IOException {
        MediaFormat video = null, audio = null;
        int videoIndex = -1, audioIndex = -1;
        for (int i = 0; i < extractor.getTrackCount(); i++) {
            MediaFormat f = extractor.getTrackFormat(i);
            String mime = f.getString(MediaFormat.KEY_MIME);
            if (mime == null) continue;
            if (mime.startsWith("video/")) {
                if (video != null || (!mime.equals(MediaFormat.MIMETYPE_VIDEO_AVC)
                        && !mime.equals(MediaFormat.MIMETYPE_VIDEO_HEVC)))
                    throw new IOException("Local export needs one H.264 or HEVC video track.");
                video = f;
                videoIndex = i;
            } else if (mime.startsWith("audio/")) {
                if (audio != null || !mime.equals(MediaFormat.MIMETYPE_AUDIO_AAC))
                    throw new IOException("Local export supports no audio or one AAC track; other audio isn't dropped.");
                audio = f;
                audioIndex = i;
            } else if (mime.startsWith("text/") || mime.startsWith("application/ttml")
                    || mime.startsWith("application/x-subrip") || mime.startsWith("application/mp4vtt")
                    || mime.startsWith("application/cea-")) {
                throw new IOException("On-phone export does not copy subtitles. Use the laptop/VPS for this clip.");
            } else if (!mime.startsWith("application/")) {
                throw new IOException("Unsupported media track.");
            }
            // Android camera motion/location metadata is not copied; visual orientation is set explicitly.
        }
        if (video == null || !video.containsKey(MediaFormat.KEY_DURATION))
            throw new IOException("The source video has no supported video duration.");
        long duration = video.getLong(MediaFormat.KEY_DURATION);
        int width = video.getInteger(MediaFormat.KEY_WIDTH);
        int height = video.getInteger(MediaFormat.KEY_HEIGHT);
        if (duration < 1 || duration > MAX_SOURCE_US || width < 1 || height < 1
                || width > 4096 || height > 4096 || (long) width * height > 4096L * 2160)
            throw new IOException("Choose a video up to 20 minutes and no larger than 4K.");
        int rotation = video.containsKey(MediaFormat.KEY_ROTATION) ? video.getInteger(MediaFormat.KEY_ROTATION) : 0;
        if (rotation != 0 && rotation != 90 && rotation != 180 && rotation != 270)
            throw new IOException("Source orientation can't be preserved in MP4.");
        return new Tracks(videoIndex, video, audioIndex, audio, duration, rotation);
    }

    private static void checkSource(Uri uri) throws IOException {
        if (uri == null || !ContentResolver.SCHEME_CONTENT.equals(uri.getScheme()))
            throw new IOException("Choose a source clip from Android's file picker.");
    }

    private static void checkRunning(long deadline) throws InterruptedIOException {
        if (Thread.currentThread().isInterrupted()) throw new InterruptedIOException("Local export was cancelled.");
        if (System.nanoTime() - deadline >= 0) throw new InterruptedIOException("Local export timed out.");
    }

    private AssetFileDescriptor openSource(Uri source) throws IOException {
        AssetFileDescriptor fd = context.getContentResolver().openAssetFileDescriptor(source, "r");
        if (fd == null) throw new IOException("Android couldn't open the selected source clip.");
        return fd;
    }

    private static void setSource(MediaExtractor extractor, AssetFileDescriptor source) throws IOException {
        if (source.getLength() >= 0) {
            extractor.setDataSource(source.getFileDescriptor(), source.getStartOffset(), source.getLength());
        } else if (source.getStartOffset() == 0) {
            extractor.setDataSource(source.getFileDescriptor());
        } else {
            throw new IOException("The selected provider doesn't expose a seekable clip.");
        }
    }
}
