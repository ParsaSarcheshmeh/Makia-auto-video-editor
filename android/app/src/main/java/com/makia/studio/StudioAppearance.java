package com.makia.studio;

import android.content.Context;
import android.content.res.Configuration;
import android.graphics.Color;
import android.os.Build;

final class StudioAppearance {
    enum Mode { SYSTEM, LIGHT, DARK;
        static Mode read(String value) {
            try { return valueOf(value); }
            catch (IllegalArgumentException | NullPointerException ignored) { return SYSTEM; }
        }
    }

    record Colors(boolean dark, int background, int panel, int stroke, int ink,
                  int muted, int action, int detail, int actionInk, int glassTop, int glassBottom) {}

    static Colors resolve(Context context, Mode mode) { return resolve(context, mode, false); }

    static Colors resolve(Context context, Mode mode, boolean wallpaper) {
        boolean dark = mode == Mode.DARK || (mode == Mode.SYSTEM &&
                (context.getResources().getConfiguration().uiMode & Configuration.UI_MODE_NIGHT_MASK)
                        == Configuration.UI_MODE_NIGHT_YES);
        int action = dark ? 0xFFE9FF81 : 0xFF3D5500;
        int detail = dark ? 0xFFCDBDFE : 0xFF5B4194;
        int bg = dark ? 0xFF100F17 : 0xFFF8F7FB;
        int panel = dark ? 0xFF1C1A27 : 0xFFFFFFFF;
        int ink = dark ? 0xFFF5F2FB : 0xFF24202D;
        if (wallpaper && Build.VERSION.SDK_INT >= 31) {
            bg = context.getColor(dark ? android.R.color.system_neutral1_900 : android.R.color.system_neutral1_50);
            panel = context.getColor(dark ? android.R.color.system_neutral1_800 : android.R.color.system_neutral1_10);
            ink = context.getColor(dark ? android.R.color.system_neutral1_50 : android.R.color.system_neutral1_900);
            action = context.getColor(dark ? android.R.color.system_accent1_200 : android.R.color.system_accent1_700);
            detail = context.getColor(dark ? android.R.color.system_accent2_200 : android.R.color.system_accent2_800);
        }
        action = readable(action, panel, dark ? Color.WHITE : Color.BLACK);
        detail = readable(detail, bg, dark ? Color.WHITE : Color.BLACK);
        return new Colors(dark, bg, panel, dark ? mix(ink, panel, .30f) : mix(ink, panel, .19f),
                ink, readable(mix(ink, panel, .72f), panel, ink), action, detail,
                contrast(action, Color.WHITE) >= contrast(action, Color.BLACK) ? Color.WHITE : Color.BLACK,
                mix(action, panel, dark ? .19f : .07f), mix(detail, panel, dark ? .07f : .03f));
    }

    static int readable(int proposed, int base, int fallback) {
        return contrast(proposed, base) >= 4.5 ? proposed : fallback;
    }

    static double contrast(int a, int b) {
        double l = Math.max(Color.luminance(a), Color.luminance(b));
        double d = Math.min(Color.luminance(a), Color.luminance(b));
        return (l + .05) / (d + .05);
    }

    static int mix(int color, int base, float amount) {
        return Color.rgb(Math.round(Color.red(base) + (Color.red(color) - Color.red(base)) * amount),
                Math.round(Color.green(base) + (Color.green(color) - Color.green(base)) * amount),
                Math.round(Color.blue(base) + (Color.blue(color) - Color.blue(base)) * amount));
    }
}
