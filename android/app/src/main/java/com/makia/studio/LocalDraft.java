package com.makia.studio;

import android.content.SharedPreferences;
import android.net.Uri;

/** One local edit; source remains in the user-selected document provider. */
record LocalDraft(Uri uri, long start, long end, long playhead, boolean mute, int speed, int rotate) {
    static final String PREFS = "studio_local_draft";

    static Uri source(String value) {
        if (value == null || value.trim().isEmpty() || value.length() > 4096) return null;
        Uri uri = Uri.parse(value);
        return "content".equals(uri.getScheme()) && uri.getAuthority() != null && !uri.getAuthority().trim().isEmpty() ? uri : null;
    }

    static LocalDraft read(SharedPreferences prefs) {
        try {
            Uri uri = source(prefs.getString("source", null));
            if (uri == null) return null;
            long start = bounded(prefs.getLong("start", 0)), end = bounded(prefs.getLong("end", 0));
            int speed = prefs.getInt("speed", 1), rotation = prefs.getInt("rotation", 0);
            return new LocalDraft(uri, end > start ? start : 0, end > start ? end : 0,
                    bounded(prefs.getLong("playhead", 0)), prefs.getBoolean("mute", false),
                    speed >= 0 && speed < 4 ? speed : 1,
                    rotation == 90 || rotation == 180 || rotation == 270 ? rotation : 0);
        } catch (ClassCastException malformed) { return null; }
    }

    void save(SharedPreferences prefs) {
        prefs.edit().clear().putString("source", uri.toString())
                .putLong("start", bounded(start)).putLong("end", bounded(end))
                .putLong("playhead", bounded(playhead)).putBoolean("mute", mute)
                .putInt("speed", speed).putInt("rotation", rotate).apply();
    }

    private static long bounded(long ms) { return Math.min(Integer.MAX_VALUE, Math.max(0, ms)); }
}
