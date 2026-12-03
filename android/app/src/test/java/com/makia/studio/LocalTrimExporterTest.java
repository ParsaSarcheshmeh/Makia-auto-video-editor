package com.makia.studio;

import static org.junit.Assert.*;

import java.io.IOException;
import org.junit.Test;

public class LocalTrimExporterTest {
    @Test public void revealsPrecedingAndFollowingKeyframeInReview() throws IOException {
        var range = LocalTrimExporter.alignedRange(2_100, 7_600, 1_999_777, 8_123_456, 9_123_456);
        assertEquals(new LocalTrimExporter.Plan(2_100, 7_600, 1_999, 8_124), range.plan(2_100, 7_600));
    }

    @Test public void finalTrimSupportsSubMillisecondSourceDuration() throws IOException {
        var range = LocalTrimExporter.alignedRange(500, 9_124, 0, 9_123_456, 9_123_456);
        assertEquals(new LocalTrimExporter.Plan(500, 9_124, 0, 9_124), range.plan(500, 9_124));
    }

    @Test public void refusesTruncationAndOversizedKeyframeExpansion() {
        assertThrows(IOException.class,
                () -> LocalTrimExporter.alignedRange(2_000, 8_000, 3_000_000, 9_000_000, 20_000_000));
        assertThrows(IOException.class,
                () -> LocalTrimExporter.alignedRange(2_000, 8_000, 0, 7_999_999, 20_000_000));
        assertThrows(IOException.class,
                () -> LocalTrimExporter.alignedRange(2_000, 8_000, 0, 61_000_000, 70_000_000));
        assertThrows(IOException.class,
                () -> LocalTrimExporter.alignedRange(2_000, 8_000, 0, 30_000_000, 20_000_000));
    }
}
