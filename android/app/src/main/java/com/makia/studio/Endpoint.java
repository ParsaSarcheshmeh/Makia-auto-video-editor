package com.makia.studio;

import java.net.URI;
import java.net.URLEncoder;
import java.nio.charset.StandardCharsets;

final class Endpoint {
    private final URI base;

    Endpoint(String address) {
        URI input;
        try { input = URI.create(address.trim()); }
        catch (IllegalArgumentException e) { throw invalid(); }
        if (!"https".equalsIgnoreCase(input.getScheme()) || input.getHost() == null ||
                input.getRawUserInfo() != null || input.getRawQuery() != null ||
                input.getRawFragment() != null || input.getPort() == 0 || input.getPort() > 65535 ||
                !(input.getRawPath().isEmpty() || input.getRawPath().equals("/"))) {
            throw invalid();
        }
        base = URI.create("https://" + input.getRawAuthority());
    }

    URI request(String path) {
        if (!path.startsWith("/") || path.startsWith("//") || path.indexOf('\\') >= 0)
            throw new IllegalArgumentException("Invalid Studio route.");
        URI target = base.resolve(path);
        if (!base.getRawAuthority().equals(target.getRawAuthority()) ||
                !"https".equals(target.getScheme()) || target.getRawFragment() != null)
            throw new IllegalArgumentException("Invalid Studio route.");
        return target;
    }

    static String encode(String input) {
        try { return URLEncoder.encode(input, StandardCharsets.UTF_8.name()).replace("+", "%20"); }
        catch (java.io.UnsupportedEncodingException impossible) { throw new AssertionError(impossible); }
    }

    static String validateToken(String token) {
        String value = token.trim();
        if (value.length() < 16 || value.length() > 256 || !value.matches("[A-Za-z0-9._~+/=-]+"))
            throw new IllegalArgumentException("Enter the Studio pairing token.");
        return value;
    }

    @Override public String toString() { return base.toString(); }
    private static IllegalArgumentException invalid() {
        return new IllegalArgumentException("Enter a trusted HTTPS address, with no path, e.g. https://studio.example.com.");
    }
}
