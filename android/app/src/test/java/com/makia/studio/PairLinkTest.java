package com.makia.studio;

import org.junit.Test;

import static org.junit.Assert.assertEquals;

/** QR payloads decode the HTTPS origin, token, and optional certificate pin without accepting weaker links. */
public class PairLinkTest {
    private static final String TOKEN = "abcdefghijklmnopqrstuvwxyz0123456789ABCDEF";
    private static final String PIN = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    @Test public void parsesPinnedLocalCode() {
        PairLink link = PairLink.parse("makia://pair?o=https%3A%2F%2F192.168.1.5%3A8443&t=" + TOKEN + "&f=" + PIN);
        assertEquals("https://192.168.1.5:8443", link.origin);
        assertEquals(TOKEN, link.token);
        assertEquals(PIN, link.pin);
    }

    @Test public void publicCodeMayOmitPin() {
        assertEquals("", PairLink.parse("makia://pair?o=https%3A%2F%2Fstudio.example.com&t=" + TOKEN).pin);
    }

    @Test(expected = IllegalArgumentException.class)
    public void rejectsHttpOrigin() { PairLink.parse("makia://pair?o=http%3A%2F%2F192.168.1.5&t=" + TOKEN); }

    @Test(expected = IllegalArgumentException.class)
    public void rejectsWrongPinLength() { PairLink.parse("makia://pair?o=https%3A%2F%2F192.168.1.5&t=" + TOKEN + "&f=bad"); }
}
