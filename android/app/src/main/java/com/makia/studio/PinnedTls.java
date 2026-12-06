package com.makia.studio;

import android.net.http.SslCertificate;
import android.os.Build;

import java.security.MessageDigest;
import java.security.cert.CertificateException;
import java.security.cert.X509Certificate;
import java.util.Locale;

import javax.net.ssl.HostnameVerifier;
import javax.net.ssl.SSLContext;
import javax.net.ssl.SSLSession;
import javax.net.ssl.SSLSocketFactory;
import javax.net.ssl.X509TrustManager;

/** Trusts exactly the certificate hash carried by a desktop QR code; an empty pin leaves public HTTPS trust unchanged. */
final class PinnedTls {
    private PinnedTls() {}

    static SSLSocketFactory socketFactory(String pin) throws Exception {
        PinnedTrust trust = new PinnedTrust(pin);
        SSLContext context = SSLContext.getInstance("TLS");
        context.init(null, new X509TrustManager[]{trust}, null);
        return context.getSocketFactory();
    }

    static HostnameVerifier hostnameVerifier(String pin) {
        return (host, session) -> {
            try {
                java.security.cert.Certificate[] chain = session.getPeerCertificates();
                return chain.length > 0 && chain[0] instanceof X509Certificate cert && matches(cert, pin);
            } catch (Exception ignored) {
                return false;
            }
        };
    }

    static boolean matches(X509Certificate certificate, String pin) {
        if (certificate == null || pin == null || !pin.matches("[0-9a-f]{64}")) return false;
        try {
            return pin.equals(hex(MessageDigest.getInstance("SHA-256").digest(certificate.getEncoded())));
        } catch (Exception ignored) {
            return false;
        }
    }

    static boolean matches(SslCertificate certificate, String pin) {
        // SslCertificate exposes the X509Certificate only from API 29. Older phones fail closed for the WebView;
        // the native API is unaffected because its trust manager receives an X509Certificate directly.
        if (certificate != null && Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            try { return matches(certificate.getX509Certificate(), pin); }
            catch (RuntimeException ignored) { return false; }
        }
        return false;
    }

    static String hash(byte[] encoded) {
        try { return hex(MessageDigest.getInstance("SHA-256").digest(encoded)); }
        catch (Exception impossible) { throw new AssertionError(impossible); }
    }

    private static String hex(byte[] bytes) {
        StringBuilder result = new StringBuilder(bytes.length * 2);
        for (byte value : bytes) result.append(String.format(Locale.ROOT, "%02x", value & 0xff));
        return result.toString();
    }

    private static final class PinnedTrust implements X509TrustManager {
        private final String pin;
        PinnedTrust(String pin) { this.pin = pin; }
        @Override public void checkClientTrusted(X509Certificate[] chain, String authType) throws CertificateException {}
        @Override public void checkServerTrusted(X509Certificate[] chain, String authType) throws CertificateException {
            if (chain == null || chain.length == 0 || !matches(chain[0], pin))
                throw new CertificateException("The desktop certificate does not match the pairing QR code.");
        }
        @Override public X509Certificate[] getAcceptedIssuers() { return new X509Certificate[0]; }
    }
}
