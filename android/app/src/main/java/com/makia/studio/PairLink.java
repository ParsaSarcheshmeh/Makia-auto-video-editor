package com.makia.studio;

import java.net.URI;
import java.net.URLDecoder;
import java.nio.charset.StandardCharsets;

/** Validates the desktop QR payload before any address, token, or certificate pin reaches the connection form. */
final class PairLink {
    final String origin;
    final String token;
    final String pin;

    private PairLink(String origin, String token, String pin) {
        this.origin = origin;
        this.token = token;
        this.pin = pin;
    }

    static PairLink parse(String text) {
        URI link;
        try { link = URI.create(text == null ? "" : text.trim()); }
        catch (RuntimeException bad) { throw invalid(); }
        if (!"makia".equalsIgnoreCase(link.getScheme()) || !"pair".equalsIgnoreCase(link.getAuthority())) throw invalid();
        String origin = parameter(link, "o");
        String token = parameter(link, "t");
        String pin = parameter(link, "f");
        if (origin == null || token == null) throw new IllegalArgumentException("That QR code has no Studio pairing token.");
        String address = new Endpoint(origin).toString();
        String secret = Endpoint.validateToken(token);
        if (pin == null) pin = "";
        if (!pin.isEmpty() && !pin.matches("[0-9a-f]{64}"))
            throw new IllegalArgumentException("That QR code has an invalid certificate pin.");
        return new PairLink(address, secret, pin);
    }

    private static String parameter(URI link, String wanted) {
        String query = link.getRawQuery();
        if (query == null) return null;
        for (String item : query.split("&", -1)) {
            int equals = item.indexOf('=');
            String key = equals < 0 ? item : item.substring(0, equals);
            if (!wanted.equals(decode(key))) continue;
            return decode(equals < 0 ? "" : item.substring(equals + 1));
        }
        return null;
    }

    private static String decode(String value) {
        try { return URLDecoder.decode(value, StandardCharsets.UTF_8.name()); }
        catch (Exception impossible) { throw invalid(); }
    }

    private static IllegalArgumentException invalid() {
        return new IllegalArgumentException("Scan the Makia pairing QR code shown on the computer.");
    }
}
