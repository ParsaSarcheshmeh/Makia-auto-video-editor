package com.makia.studio;

import static org.junit.Assert.*;

import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.io.InterruptedIOException;
import java.nio.FloatBuffer;
import java.nio.file.Files;
import java.util.Arrays;
import java.util.Collections;
import java.util.concurrent.TimeUnit;

import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

public class LocalAutoEditEngineTest {
    @Rule public TemporaryFolder files = new TemporaryFolder();

    @Test public void prefersClustersAndKeepsRangeInsideClip() throws IOException {
        var result = LocalAutoEditEngine.choose(30_000, Arrays.asList(
                new LocalAutoEditEngine.Sample(500, .99f),
                new LocalAutoEditEngine.Sample(22_000, .92f),
                new LocalAutoEditEngine.Sample(27_000, .95f),
                new LocalAutoEditEngine.Sample(29_000, .95f)));
        assertEquals(new LocalAutoEditEngine.Suggestion(22_000, 30_000), result);
    }

    @Test public void shortClipRetainedAndInsufficientEvidenceFails() throws IOException {
        assertEquals(new LocalAutoEditEngine.Suggestion(0, 2_500), LocalAutoEditEngine.choose(2_500,
                Collections.singletonList(new LocalAutoEditEngine.Sample(1000, .9f))));
        assertThrows(IOException.class, () -> LocalAutoEditEngine.choose(2_500, Arrays.asList(
                new LocalAutoEditEngine.Sample(1000, .59f),
                new LocalAutoEditEngine.Sample(1500, Float.NaN))));
    }

    @Test public void padsWithBlackAndKeepsBgrChannelOrdering() {
        int area = 320 * 320;
        var output = FloatBuffer.allocate(3 * area);
        output.put(0, 42);
        LocalAutoEditEngine.fillInput(output, new int[]{0x11_22_33}, 1, 1);
        int centerFirst = 159 * 320 + 159;
        assertEquals(0f, output.get(0), 0f);
        assertEquals(0x33, output.get(centerFirst), 0f);
        assertEquals(0x22, output.get(area + centerFirst), 0f);
        assertEquals(0x11, output.get(2 * area + centerFirst), 0f);
        assertEquals(0, output.position());
    }

    @Test public void missingAndCorruptWeightsAreNeverUsable() throws IOException {
        LocalAutoEditModel model = new LocalAutoEditModel(files.getRoot());
        assertFalse(model.isVerified());
        assertThrows(IOException.class, model::loadVerified);
        Files.write(files.getRoot().toPath().resolve("makia-yunet-2026may.onnx"),
                new byte[LocalAutoEditModel.SIZE]);
        assertFalse(model.isVerified());
        assertThrows(IOException.class, model::loadVerified);
    }

    @Test public void failsClosedOnTruncatedOversizedReplacedAndCancelledDownload() {
        for (int size : new int[]{0, LocalAutoEditModel.SIZE - 1, LocalAutoEditModel.SIZE,
                LocalAutoEditModel.SIZE + 1}) {
            long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(30);
            assertThrows(IOException.class, () -> LocalAutoEditModel.verify(
                    new ByteArrayInputStream(new byte[size]), deadline));
        }
        Thread.currentThread().interrupt();
        try {
            assertThrows(InterruptedIOException.class, () -> LocalAutoEditModel.verify(
                    new ByteArrayInputStream(new byte[0]), System.nanoTime() + TimeUnit.SECONDS.toNanos(30)));
        } finally {
            Thread.interrupted();
        }
    }
}
