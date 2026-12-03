package com.makia.studio;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.Rect;
import android.graphics.RectF;
import android.graphics.Typeface;
import android.view.MotionEvent;
import android.view.View;

final class TrimTimeline extends View {
    interface Change { void onTime(long time, int handle); }
    private final Paint p = new Paint(Paint.ANTI_ALIAS_FLAG | Paint.FILTER_BITMAP_FLAG);
    private final RectF target = new RectF();
    private final Rect source = new Rect();
    private final String[] ticks = new String[4];
    private long tickDuration = -1;
    private Bitmap[] frames;
    long duration, start, end, playhead;
    long minSpan = 50;
    Change change;
    private int mode;
    private int edge = 0xFFE9FF81, ghost = 0xFF847EA0, handleInk = 0xFF2B3217, track = 0xFF272433, ticksLow = 0xFF454152;

    void appearance(StudioAppearance.Colors colors) {
        edge = colors.action();
        ghost = colors.muted();
        handleInk = colors.actionInk();
        track = colors.glassBottom();
        ticksLow = colors.stroke();
        invalidate();
    }
    private final float scale;
    TrimTimeline(Context context) {
        super(context);
        scale = getResources().getDisplayMetrics().density;
        setImportantForAccessibility(IMPORTANT_FOR_ACCESSIBILITY_NO);
        setLayerType(LAYER_TYPE_NONE, null);
    }

    void frames(Bitmap[] frames) { this.frames = frames; invalidate(); }
    private float left() { return 11 * scale; }
    private float width() { return Math.max(1, getWidth() - left() * 2); }
    private float at(long value) { return left() + width() * (duration == 0 ? 0f : (float) value / duration); }
    private long time(float pixel) { return Math.max(0, Math.min(duration, Math.round((pixel - left()) / width() * duration))); }
    private void fill(int color) { p.setColor(color); p.setStyle(Paint.Style.FILL); }

    @Override public void onDraw(Canvas c) {
        super.onDraw(c);
        float st = left(), w = width(), y = 30 * scale, bottom = 88 * scale;
        p.setTypeface(Typeface.MONOSPACE); p.setTextSize(9 * scale);
        if (tickDuration != duration) {
            tickDuration = duration;
            for (int i = 0; i < ticks.length; i++) ticks[i] = MainActivity.time(duration * i / ticks.length);
        }
        for (int i = 0; i <= 16; i++) {
            float x = st + w * i / 16;
            boolean big = i % 4 == 0;
            fill(big ? ghost : ticksLow);
            c.drawRect(x, (big ? 19 : 22) * scale, x + scale, 27 * scale, p);
            if (big && i < 16) c.drawText(ticks[i / 4], x, 14 * scale, p);
        }
        fill(track);
        c.drawRoundRect(st, y, st + w, bottom, 8 * scale, 8 * scale, p);
        if (frames != null) {
            float tile = w / frames.length;
            for (int i = 0; i < frames.length; i++) {
                Bitmap bitmap = frames[i];
                if (bitmap == null) continue;
                float x = st + i * tile;
                target.set(x + 1, y + 1, x + tile - 1, bottom - 1);
                int bw = bitmap.getWidth(), bh = bitmap.getHeight();
                float aspect = target.width() / target.height();
                int cw = Math.min(bw, Math.round(bh * aspect));
                int ch = Math.min(bh, Math.round(bw / aspect));
                source.set((bw - cw) / 2, (bh - ch) / 2, (bw + cw) / 2, (bh + ch) / 2);
                c.drawBitmap(bitmap, source, target, p);
            }
        }
        float a = at(start), b = at(end);
        fill(0xB5101015);
        c.drawRect(st, y, a, bottom, p); c.drawRect(b, y, st + w, bottom, p);
        p.setStyle(Paint.Style.STROKE); p.setStrokeWidth(2 * scale); p.setColor(edge);
        c.drawRoundRect(a, y, b, bottom, 4 * scale, 4 * scale, p);
        drawHandle(c, a, y, bottom);
        drawHandle(c, b, y, bottom);
        float position = at(playhead);
        fill(Color.BLACK); c.drawRect(position - scale, 25 * scale, position + 2.5f * scale, bottom + 10 * scale, p);
        c.drawCircle(position + .75f * scale, bottom + 10 * scale, 4 * scale, p);
        fill(Color.WHITE); c.drawRect(position, 25 * scale, position + 1.5f * scale, bottom + 10 * scale, p);
        c.drawCircle(position + .75f * scale, bottom + 10 * scale, 3 * scale, p);
    }

    private void drawHandle(Canvas c, float x, float y, float bottom) {
        fill(edge); c.drawRoundRect(x - 5 * scale, y, x + 5 * scale, bottom, 4 * scale, 4 * scale, p);
        fill(handleInk); c.drawRoundRect(x - scale, y + 22 * scale, x + scale, y + 37 * scale, scale, scale, p);
    }

    @Override public boolean performClick() {
        super.performClick();
        return true;
    }

    @Override public boolean onTouchEvent(MotionEvent event) {
        if (!isEnabled() || duration <= 0 || change == null) return false;
        float x = event.getX();
        switch (event.getActionMasked()) {
            case MotionEvent.ACTION_DOWN:
                getParent().requestDisallowInterceptTouchEvent(true);
                float a = Math.abs(x - at(start)), b = Math.abs(x - at(end));
                mode = Math.min(a, b) <= 19 * scale ? a < b ? 1 : 2 : 0;
                change.onTime(time(x), mode);
                return true;
            case MotionEvent.ACTION_MOVE:
                change.onTime(time(x), mode);
                return true;
            case MotionEvent.ACTION_UP:
                change.onTime(time(x), mode);
                if (mode == 0) performClick();
                getParent().requestDisallowInterceptTouchEvent(false);
                return true;
            case MotionEvent.ACTION_CANCEL:
                getParent().requestDisallowInterceptTouchEvent(false);
                return true;
            default: return super.onTouchEvent(event);
        }
    }
}
