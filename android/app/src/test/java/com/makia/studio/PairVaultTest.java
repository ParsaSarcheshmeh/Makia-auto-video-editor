package com.makia.studio;

import android.content.SharedPreferences;

import org.junit.Test;
import org.junit.runner.RunWith;
import org.robolectric.RobolectricTestRunner;
import org.robolectric.RuntimeEnvironment;
import org.robolectric.annotation.Config;

import javax.crypto.KeyGenerator;
import javax.crypto.SecretKey;

import static org.junit.Assert.*;

/** The remembered pairing round-trips through AES-GCM, never stores the token in plain form, and degrades to
 *  "not paired" (never a crash) on a corrupted entry. */
@RunWith(RobolectricTestRunner.class)
@Config(sdk = 35)
public class PairVaultTest {
    private static SecretKey testKey() throws Exception {
        KeyGenerator generator = KeyGenerator.getInstance("AES");
        generator.init(256);
        return generator.generateKey();
    }

    @Test public void roundTripsAndClears() throws Exception {
        SharedPreferences prefs = RuntimeEnvironment.getApplication().getSharedPreferences("test_pair_vault", 0);
        prefs.edit().clear().commit();
        SecretKey key = testKey();
        PairVault vault = new PairVault(prefs, () -> key);
        assertNull(vault.load());
        String token = "abcdefghijklmnopqrstuvwxyz0123456789ABCDEF";
        vault.save("https://studio.example.com", token, 1);
        String[] loaded = vault.load();
        assertNotNull(loaded);
        assertEquals("https://studio.example.com", loaded[0]);
        assertEquals(token, loaded[1]);
        assertEquals("1", loaded[2]);
        assertFalse(prefs.getString("ciphertext", "").contains(token));
        assertFalse(prefs.getString("ciphertext", "").contains("abcdefghijklmnopqrstuvwxyz"));
        vault.clear();
        assertNull(vault.load());
    }

    @Test public void corruptedEntryReadsAsUnpaired() throws Exception {
        SharedPreferences prefs = RuntimeEnvironment.getApplication().getSharedPreferences("test_pair_vault_bad", 0);
        prefs.edit().clear().commit();
        SecretKey key = testKey();
        PairVault vault = new PairVault(prefs, () -> key);
        vault.save("https://studio.example.com", "abcdefghijklmnopqrstuvwxyz0123456789ABCDEF", 0);
        prefs.edit().putString("ciphertext", "aGVsbG8=").apply();
        assertNull(vault.load());
    }
}
