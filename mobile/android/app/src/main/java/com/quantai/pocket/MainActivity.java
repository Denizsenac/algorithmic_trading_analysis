package com.quantai.pocket;

import android.app.Activity;
import android.content.Intent;
import android.content.SharedPreferences;
import android.graphics.Color;
import android.net.Uri;
import android.os.Bundle;
import android.view.View;
import android.webkit.WebResourceRequest;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.TextView;

public class MainActivity extends Activity {
    private LinearLayout root;
    private WebView webView;
    private SharedPreferences prefs;
    private String serverUrl;

    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        getWindow().setStatusBarColor(Color.rgb(11, 16, 24));
        prefs = getSharedPreferences("quantai", MODE_PRIVATE);
        serverUrl = prefs.getString("server", "");
        if (serverUrl.isEmpty()) showConnectForm(); else showApp();
    }

    private void showConnectForm() {
        root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setPadding(40, 70, 40, 32);
        root.setBackgroundColor(Color.rgb(11, 16, 24));
        TextView title = new TextView(this);
        title.setText("Connect QuantAI Pocket");
        title.setTextColor(Color.WHITE);
        title.setTextSize(24);
        root.addView(title);
        TextView help = new TextView(this);
        help.setText("Run mobile_app.py on your computer. Connect your phone to the same Wi-Fi, then enter the computer's address with port 8000 (for example, http://192.168.1.25:8000).\n\nKeep the computer and its app running while you use this APK.");
        help.setTextColor(Color.LTGRAY);
        help.setTextSize(15);
        help.setPadding(0, 20, 0, 20);
        root.addView(help);
        EditText input = new EditText(this);
        input.setSingleLine(true);
        input.setHint("http://192.168.1.25:8000");
        input.setTextColor(Color.WHITE);
        input.setHintTextColor(Color.GRAY);
        input.setText(serverUrl);
        root.addView(input);
        Button connect = new Button(this);
        connect.setText("Connect");
        root.addView(connect);
        connect.setOnClickListener(v -> {
            String candidate = input.getText().toString().trim().replaceAll("/+$", "");
            if (!(candidate.startsWith("http://") || candidate.startsWith("https://"))) {
                input.setError("Enter a full address starting with http:// or https://");
                return;
            }
            serverUrl = candidate;
            prefs.edit().putString("server", serverUrl).apply();
            showApp();
        });
        setContentView(root);
    }

    private void showApp() {
        webView = new WebView(this);
        webView.getSettings().setJavaScriptEnabled(true);
        webView.getSettings().setDomStorageEnabled(true);
        webView.setBackgroundColor(Color.rgb(11, 16, 24));
        webView.setWebViewClient(new WebViewClient() {
            @Override public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest request) {
                Uri uri = request.getUrl();
                if (uri.getHost() != null && uri.getHost().equals(Uri.parse(serverUrl).getHost())) return false;
                startActivity(new Intent(Intent.ACTION_VIEW, uri));
                return true;
            }
        });
        setContentView(webView);
        webView.loadUrl(serverUrl);
    }

    @Override public void onBackPressed() {
        if (webView != null && webView.canGoBack()) webView.goBack();
        else super.onBackPressed();
    }
}
