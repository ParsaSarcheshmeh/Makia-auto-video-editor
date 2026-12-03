package com.makia.studio;

public final class EndpointTest {
    public static void main(String[] args) {
        Endpoint remote = new Endpoint("https://studio.example:8443/");
        assert remote.request("/api/health").toString().equals("https://studio.example:8443/api/health");
        assert new Endpoint("https://[fd00::1]:8443").request("/api/health").toString().contains("[fd00::1]");
        assert Endpoint.encode("/x #?+").equals("%2Fx%20%23%3F%2B");
        rejects(() -> new Endpoint("http://192.168.1.10"));
        rejects(() -> new Endpoint("https://studio.example:65536"));
        rejects(() -> new Endpoint("https://studio.example:0"));
        rejects(() -> new Endpoint("https://person@studio.example"));
        rejects(() -> new Endpoint("https://studio.example/edit"));
        rejects(() -> new Endpoint("https://studio.example?bearer=x"));
        rejects(() -> remote.request("//third-party.example/path"));
        rejects(() -> remote.request("/a#x"));
        rejects(() -> Endpoint.validateToken("abcdefghijklmnopqrstuvwxyz\r\ninjected"));
        assert Endpoint.validateToken("abcdefghijklmnopqrstuvwxyz") .equals("abcdefghijklmnopqrstuvwxyz");
        System.out.println("Endpoint validation passed");
    }

    private static void rejects(Runnable r) {
        try { r.run(); }
        catch (IllegalArgumentException expected) { return; }
        throw new AssertionError("unexpectedly accepted");
    }
}
