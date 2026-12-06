package com.makia.studio;

import android.content.SharedPreferences;

import java.nio.charset.StandardCharsets;
import java.security.KeyStore;
import java.util.Base64;

import javax.crypto.Cipher;
import javax.crypto.KeyGenerator;
import javax.crypto.SecretKey;
import javax.crypto.spec.GCMParameterSpec;

/**
 * Remembers the paired computer's address and token on this phone, so process death does not force the user to
 * type a 64-character token again.
 *
 * The token is stored AES-GCM-encrypted with a key generated into the Android Keystore; the key itself never
 * leaves the device's secure storage and only ciphertext + IV touch SharedPreferences. Any failure along the
 * way (no Keystore, a corrupted entry, a wiped key) reads as "not paired" instead of crashing: pairing again
 * simply overwrites the entry. This class never logs the token or the decrypted value.
 */
final class PairVault {
    interface KeySource {
        SecretKey key() throws Exception;
    }

    private static final String ALIAS = "makia_pairing_key";
    private static final int GCM_BITS = 128;

    private final SharedPreferences prefs;
    private final KeySource keys;

    PairVault(SharedPreferences prefs) {
        this(prefs, PairVault::keystoreKey);
    }

    PairVault(SharedPreferences prefs, KeySource keys) {
        this.prefs = prefs;
        this.keys = keys;
    }

    void save(String address, String token, int mode) {
        save(address, token, "", mode);
    }

    void save(String address, String token, String pin, int mode) {
        try {
            Cipher cipher = Cipher.getInstance("AES/GCM/NoPadding");
            cipher.init(Cipher.ENCRYPT_MODE, keys.key());
            byte[] encrypted = cipher.doFinal((token + "\n" + pin).getBytes(StandardCharsets.UTF_8));
            prefs.edit()
                    .putString("address", address)
                    .putInt("mode", mode)
                    .putString("iv", Base64.getEncoder().encodeToString(cipher.getIV()))
                    .putString("ciphertext", Base64.getEncoder().encodeToString(encrypted))
                    .apply();
        } catch (Exception ignored) {
            // Stays session-only: pairing itself still works, it just is not remembered.
        }
    }

    /** {address, token, mode, pin} or null when nothing usable is stored. */
    String[] load() {
        try {
            String address = prefs.getString("address", "");
            String iv = prefs.getString("iv", "");
            String ciphertext = prefs.getString("ciphertext", "");
            if (address.isEmpty() || iv.isEmpty() || ciphertext.isEmpty()) return null;
            Cipher cipher = Cipher.getInstance("AES/GCM/NoPadding");
            cipher.init(Cipher.DECRYPT_MODE, keys.key(),
                    new GCMParameterSpec(GCM_BITS, Base64.getDecoder().decode(iv)));
            String secret = new String(cipher.doFinal(Base64.getDecoder().decode(ciphertext)), StandardCharsets.UTF_8);
            int separator = secret.indexOf('\n');
            String token = separator < 0 ? secret : secret.substring(0, separator);
            String pin = separator < 0 ? "" : secret.substring(separator + 1);
            if (!pin.isEmpty() && !pin.matches("[0-9a-f]{64}")) return null;
            return new String[]{address, Endpoint.validateToken(token), String.valueOf(prefs.getInt("mode", 2)), pin};
        } catch (Exception ignored) {
            return null;
        }
    }

    boolean hasSaved() {
        return load() != null;
    }

    void clear() {
        prefs.edit().clear().apply();
    }

    private static SecretKey keystoreKey() throws Exception {
        KeyStore store = KeyStore.getInstance("AndroidKeyStore");
        store.load(null);
        KeyStore.Entry entry = store.getEntry(ALIAS, null);
        if (entry instanceof KeyStore.SecretKeyEntry) {
            return ((KeyStore.SecretKeyEntry) entry).getSecretKey();
        }
        KeyGenerator generator = KeyGenerator.getInstance("AES", "AndroidKeyStore");
        generator.init(new android.security.keystore.KeyGenParameterSpec.Builder(
                ALIAS,
                android.security.keystore.KeyProperties.PURPOSE_ENCRYPT
                        | android.security.keystore.KeyProperties.PURPOSE_DECRYPT)
                .setBlockModes(android.security.keystore.KeyProperties.BLOCK_MODE_GCM)
                .setEncryptionPaddings(android.security.keystore.KeyProperties.ENCRYPTION_PADDING_NONE)
                .build());
        return generator.generateKey();
    }
}
