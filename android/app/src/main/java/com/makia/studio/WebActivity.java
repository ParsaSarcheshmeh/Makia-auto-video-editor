package com.makia.studio;

import android.annotation.SuppressLint;
import android.app.Activity;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.Manifest;
import android.window.OnBackInvokedDispatcher;
import android.webkit.PermissionRequest;
import android.webkit.CookieManager;
import android.webkit.ValueCallback;
import android.net.http.SslError;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceRequest;
import android.webkit.SslErrorHandler;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.Toast;

/**
 * The whole studio, opened from the paired phone after the native app has exchanged its token for a session cookie.
 *
 * The page is the desktop editor's own front end, so every tab and every tool is here — not the smaller trim screen.
 * Only the origin that was paired is allowed in this window; a link leaving it opens the phone's browser instead, and
 * the session cookie is removed when the window closes. A new window needs a new exchange, so the token is never kept.
 */
public final class WebActivity extends Activity {
    public static final String ORIGIN = "origin";
    public static final String COOKIE = "cookie";
    public static final String PIN = "pin";
    private static final int PICK_FILE = 73;
    private static final int WEB_PERMISSION = 74;

    private WebView web;
    private String origin, pin;
    private ValueCallback<Uri[]> fileResult;
    private PermissionRequest webPermission;

    @Override protected void onCreate(Bundle bundle) {
        super.onCreate(bundle);
        String given = getIntent().getStringExtra(ORIGIN);
        String session = getIntent().getStringExtra(COOKIE);
        pin = getIntent().getStringExtra(PIN);
        if (pin == null) pin = "";
        if (given == null || session == null) { finish(); return; }
        origin = given.replaceAll("/+$", "");
        if (!origin.startsWith("https://")) { finish(); return; }

        web = new WebView(this);
        WebSettings settings = web.getSettings();
        settings.setJavaScriptEnabled(true);
        settings.setDomStorageEnabled(true);
        settings.setDatabaseEnabled(true);
        settings.setUseWideViewPort(true);
        settings.setAllowFileAccess(false);
        settings.setAllowContentAccess(false);
        settings.setMixedContentMode(WebSettings.MIXED_CONTENT_NEVER_ALLOW);
        settings.setMediaPlaybackRequiresUserGesture(false);

        CookieManager cookies = CookieManager.getInstance();
        cookies.setAcceptCookie(true);
        cookies.setCookie(origin, session);

        web.setWebViewClient(new WebViewClient() {
            @Override public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest request) {
                Uri uri = request.getUrl();
                if (uri != null && (origin.equals(uri.getScheme() + "://" + uri.getAuthority()))) return false;
                if (uri != null) {
                    try { startActivity(new Intent(Intent.ACTION_VIEW, uri)); }
                    catch (Exception ignored) { /* No app handles this link; stay in the studio. */ }
                }
                return true;
            }
            @Override public void onReceivedSslError(WebView view, SslErrorHandler handler, SslError error) {
                if (!pin.isEmpty() && PinnedTls.matches(error.getCertificate(), pin)) handler.proceed();
                else handler.cancel();
            }
        });
        web.setWebChromeClient(new WebChromeClient() {
            @Override public boolean onShowFileChooser(WebView view, ValueCallback<Uri[]> callback, FileChooserParams params) {
                if (fileResult != null) fileResult.onReceiveValue(null);
                fileResult = callback;
                Intent picker = new Intent(Intent.ACTION_OPEN_DOCUMENT)
                        .addCategory(Intent.CATEGORY_OPENABLE)
                        .setType("*/*")
                        .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION | Intent.FLAG_GRANT_PERSISTABLE_URI_PERMISSION);
                picker.putExtra(Intent.EXTRA_ALLOW_MULTIPLE, params != null && params.getMode() == FileChooserParams.MODE_OPEN_MULTIPLE);
                try { startActivityForResult(picker, PICK_FILE); }
                catch (Exception failure) { fileResult = null; callback.onReceiveValue(null); return false; }
                return true;
            }

            @Override public void onPermissionRequest(PermissionRequest request) {
                runOnUiThread(() -> requestWebPermission(request));
            }

            @Override public void onPermissionRequestCanceled(PermissionRequest request) {
                if (webPermission == request) webPermission = null;
            }
        });
        setContentView(web);
        // Android 13 and newer deliver the back gesture to this callback, not to onBackPressed.
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            getOnBackInvokedDispatcher().registerOnBackInvokedCallback(OnBackInvokedDispatcher.PRIORITY_DEFAULT, this::goBack);
        }
        // A killed-and-restored studio keeps its place instead of restarting at the home page.
        if (bundle != null) web.restoreState(bundle);
        else web.loadUrl(origin + "/");
    }

    /** Back leaves the studio one page at a time, and closes it from its first page. */
    private void goBack() {
        if (web != null && web.canGoBack()) web.goBack();
        else finish();
    }

    /** Lets the editor open Android's document picker and use the camera/microphone only after system permission. */
    private void requestWebPermission(PermissionRequest request) {
        if (isFinishing() || !origin.equals(request.getOrigin().getScheme() + "://" + request.getOrigin().getAuthority())) {
            request.deny();
            return;
        }
        String[] resources = request.getResources();
        boolean wantsCamera = false, wantsMic = false;
        for (String resource : resources) {
            if (PermissionRequest.RESOURCE_VIDEO_CAPTURE.equals(resource)) wantsCamera = true;
            else if (PermissionRequest.RESOURCE_AUDIO_CAPTURE.equals(resource)) wantsMic = true;
            else { request.deny(); return; }
        }
        java.util.ArrayList<String> missing = new java.util.ArrayList<>();
        if (wantsCamera && checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) missing.add(Manifest.permission.CAMERA);
        if (wantsMic && checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) missing.add(Manifest.permission.RECORD_AUDIO);
        if (missing.isEmpty()) { request.grant(resources); return; }
        if (webPermission != null) webPermission.deny();
        webPermission = request;
        requestPermissions(missing.toArray(new String[0]), WEB_PERMISSION);
    }

    @Override public void onRequestPermissionsResult(int requestCode, String[] permissions, int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        if (requestCode != WEB_PERMISSION || webPermission == null) return;
        PermissionRequest pending = webPermission;
        webPermission = null;
        boolean granted = grantResults.length > 0;
        for (int result : grantResults) granted &= result == PackageManager.PERMISSION_GRANTED;
        if (granted && !isFinishing()) pending.grant(pending.getResources());
        else {
            pending.deny();
            if (!isFinishing()) Toast.makeText(this, "Camera/microphone access is off, so the studio cannot use it here. Allow it in Android Settings → Apps → Makia → Permissions.", Toast.LENGTH_LONG).show();
        }
    }

    @Override protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode != PICK_FILE || fileResult == null) return;
        ValueCallback<Uri[]> callback = fileResult;
        fileResult = null;
        Uri[] selected = resultCode == RESULT_OK && data != null ? WebChromeClient.FileChooserParams.parseResult(resultCode, data) : null;
        callback.onReceiveValue(selected);
    }

    // Below Android 13 this is the only back entry point; the check wants the dispatcher, which is used above.
    @SuppressLint("GestureBackNavigation")
    @Override public void onBackPressed() {
        goBack();
    }

    @Override protected void onSaveInstanceState(Bundle outState) {
        super.onSaveInstanceState(outState);
        if (web != null) web.saveState(outState);
    }

    @Override protected void onDestroy() {
        if (fileResult != null) fileResult.onReceiveValue(null);
        if (webPermission != null) webPermission.deny();
        fileResult = null;
        webPermission = null;
        if (origin != null && web != null) {
            CookieManager.getInstance().setCookie(origin, "vs_remote=; Max-Age=0; Path=/");
        }
        if (web != null) {
            // Destroy the WebView itself: dropping the reference leaves its renderer (and anything it holds,
            // camera, microphone, audio) alive past this activity.
            web.stopLoading();
            web.loadUrl("about:blank");
            if (web.getParent() instanceof android.view.ViewGroup) ((android.view.ViewGroup) web.getParent()).removeView(web);
            web.removeAllViews();
            web.destroy();
            web = null;
        }
        super.onDestroy();
    }
}
