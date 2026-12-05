package com.makia.studio;

import android.animation.ValueAnimator;
import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.LinearGradient;
import android.graphics.Paint;
import android.graphics.RectF;
import android.graphics.Shader;
import android.view.View;

final class MotionArtwork extends View {
    private final Paint p = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final RectF r = new RectF();
    private float progress = 1f;
    private ValueAnimator enter;
    private Shader background;
    private StudioAppearance.Colors colors;
    private int grid = 0x266C589B, wire = 0xFFB7A5F7, interval = 0xFFE9FF81;


    MotionArtwork(Context context) {
        super(context);
        setImportantForAccessibility(IMPORTANT_FOR_ACCESSIBILITY_NO);
    }

    @Override protected void onAttachedToWindow() {
        super.onAttachedToWindow();
        if (!ValueAnimator.areAnimatorsEnabled()) return;
        enter = ValueAnimator.ofFloat(0f, 1f);
        enter.setDuration(460);
        enter.setInterpolator(new android.view.animation.DecelerateInterpolator(1.9f));
        enter.addUpdateListener(a -> { progress = (float) a.getAnimatedValue(); invalidate(); });
        enter.start();
    }

    @Override protected void onDetachedFromWindow() {
        if (enter != null) enter.cancel();
        super.onDetachedFromWindow();
    }

    @Override protected void onSizeChanged(int w, int h, int oldW, int oldH) {
        super.onSizeChanged(w, h, oldW, oldH);
        updateBackground(w, h);
    }

    void appearance(StudioAppearance.Colors palette) {
        colors = palette;
        int d = colors.detail() & 0xFFFFFF;
        grid = 0x24000000 | d;
        wire = colors.detail();
        interval = colors.action();
        updateBackground(getWidth(), getHeight());
        invalidate();
    }

    private void updateBackground(int w, int h) {
        if (w <= 0 || h <= 0 || colors == null) return;
        background = new LinearGradient(w, 0, 0, h, new int[]{
                StudioAppearance.mix(colors.detail(), colors.panel(), colors.dark() ? .26f : .19f),
                colors.glassBottom(), colors.panel()}, null, Shader.TileMode.CLAMP);
    }

    @Override protected void onDraw(Canvas c) {
        super.onDraw(c);
        float w = getWidth(), h = getHeight();
        if (w < 10 || h < 10) return;
        p.setShader(background);
        c.drawRect(0, 0, w, h, p);
        p.setShader(null);
        float step = Math.max(13, w / 24);
        p.setColor(grid);
        p.setStrokeWidth(1);
        for (float x = 0; x <= w; x += step) c.drawLine(x, 0, x, h, p);
        for (float y = 0; y <= h; y += step) c.drawLine(0, y, w, y, p);
        c.save();
        c.translate(w * .73f + (1 - progress) * w * .13f, h * .46f);
        c.rotate(-14 + progress * 4);
        p.setStyle(Paint.Style.STROKE);
        for (int i = 0; i < 3; i++) {
            float factor = .13f + i * .043f;
            p.setColor(i == 0 ? wire : (i == 1 ? 0x99000000 : 0x55000000) | (wire & 0xFFFFFF));
            p.setStrokeWidth(Math.max(1.4f, w / 350));
            r.set(-w * factor, -h * factor * 2.3f, w * factor, h * factor * 2.3f);
            c.drawRoundRect(r, 8, 8, p);
        }
        p.setStyle(Paint.Style.FILL);
        p.setColor(interval);
        r.set(-w * .037f, -w * .037f, w * .037f, w * .037f);
        c.drawRoundRect(r, 3, 3, p);
        p.setColor(colors == null ? 0xFF181625 : colors.actionInk());
        c.drawCircle(0, 0, w * .012f, p);
        c.restore();
    }
}
