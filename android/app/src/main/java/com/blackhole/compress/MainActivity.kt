package com.blackhole.compress

import android.annotation.SuppressLint
import android.app.Activity
import android.content.ContentValues
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.provider.MediaStore
import android.util.Base64
import android.webkit.JavascriptInterface
import android.webkit.ValueCallback
import android.webkit.WebChromeClient
import android.webkit.WebResourceRequest
import android.webkit.WebResourceResponse
import android.webkit.WebSettings
import android.webkit.WebView
import android.webkit.WebViewClient
import android.widget.Toast
import androidx.activity.OnBackPressedCallback
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.webkit.WebViewAssetLoader
import java.io.ByteArrayOutputStream
import java.io.File
import java.util.zip.Deflater
import java.util.zip.Inflater

class MainActivity : AppCompatActivity() {

    private lateinit var webView: WebView
    private var filePathCallback: ValueCallback<Array<Uri>>? = null

    private val fileChooserLauncher =
        registerForActivityResult(ActivityResultContracts.StartActivityForResult()) { result ->
            val callback = filePathCallback
            filePathCallback = null
            if (callback == null) return@registerForActivityResult

            if (result.resultCode == Activity.RESULT_OK && result.data != null) {
                val data = result.data!!
                val uris = mutableListOf<Uri>()
                data.clipData?.let { clip ->
                    for (i in 0 until clip.itemCount) {
                        uris.add(clip.getItemAt(i).uri)
                    }
                } ?: data.data?.let { uris.add(it) }
                callback.onReceiveValue(if (uris.isEmpty()) null else uris.toTypedArray())
            } else {
                callback.onReceiveValue(null)
            }
        }

    @SuppressLint("SetJavaScriptEnabled")
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        webView = WebView(this)
        setContentView(webView)

        val assetLoader = WebViewAssetLoader.Builder()
            .addPathHandler("/assets/", WebViewAssetLoader.AssetsPathHandler(this))
            .build()

        webView.settings.apply {
            javaScriptEnabled = true
            domStorageEnabled = true
            allowFileAccess = false
            allowContentAccess = true
            cacheMode = WebSettings.LOAD_DEFAULT
            useWideViewPort = true
            loadWithOverviewMode = true
        }

        webView.addJavascriptInterface(AndroidBridge(), "BlackHoleAndroid")

        webView.webViewClient = object : WebViewClient() {
            override fun shouldInterceptRequest(
                view: WebView,
                request: WebResourceRequest
            ): WebResourceResponse? {
                return assetLoader.shouldInterceptRequest(request.url)
            }
        }

        webView.webChromeClient = object : WebChromeClient() {
            override fun onShowFileChooser(
                webView: WebView,
                callback: ValueCallback<Array<Uri>>,
                params: FileChooserParams
            ): Boolean {
                filePathCallback?.onReceiveValue(null)
                filePathCallback = callback
                val intent = try {
                    params.createIntent()
                } catch (_: Exception) {
                    Intent(Intent.ACTION_GET_CONTENT).apply {
                        addCategory(Intent.CATEGORY_OPENABLE)
                        type = "*/*"
                    }
                }
                return try {
                    fileChooserLauncher.launch(intent)
                    true
                } catch (_: Exception) {
                    filePathCallback = null
                    false
                }
            }
        }

        onBackPressedDispatcher.addCallback(this, object : OnBackPressedCallback(true) {
            override fun handleOnBackPressed() {
                if (webView.canGoBack()) {
                    webView.goBack()
                } else {
                    finish()
                }
            }
        })

        webView.loadUrl("https://appassets.androidplatform.net/assets/www/index.html")
    }

    inner class AndroidBridge {

        @JavascriptInterface
        fun hasNativeCmix(): Boolean = NativeKernel.isLoaded

        @JavascriptInterface
        fun nativeCmixCompress(base64Input: String): String {
            if (!NativeKernel.isLoaded) throw IllegalStateException("Native C99 kernel unavailable")
            val raw = Base64.decode(base64Input, Base64.DEFAULT)
            if (raw.size > 16 * 1024 * 1024) throw IllegalArgumentException("Chunk exceeds 16 MB limit")
            val comp = NativeKernel.cmixCompress(raw)
                ?: throw IllegalStateException("Native cmixCompress failed")
            return Base64.encodeToString(comp, Base64.NO_WRAP)
        }

        @JavascriptInterface
        fun nativeCmixDecompress(base64Payload: String, origLen: Int): String {
            if (!NativeKernel.isLoaded) throw IllegalStateException("Native C99 kernel unavailable")
            if (origLen < 0 || origLen > 16 * 1024 * 1024) throw IllegalArgumentException("Invalid origLen")
            val payload = Base64.decode(base64Payload, Base64.DEFAULT)
            val raw = NativeKernel.cmixDecompress(payload, origLen)
                ?: throw IllegalStateException("Native cmixDecompress failed")
            return Base64.encodeToString(raw, Base64.NO_WRAP)
        }

        @JavascriptInterface
        fun nativePrankForward(base64Input: String): String {
            if (!NativeKernel.isLoaded) throw IllegalStateException("Native C99 kernel unavailable")
            val raw = Base64.decode(base64Input, Base64.DEFAULT)
            if (raw.size > 16 * 1024 * 1024) throw IllegalArgumentException("Chunk exceeds 16 MB limit")
            val enc = NativeKernel.prankForward(raw)
                ?: throw IllegalStateException("Native prankForward failed")
            return Base64.encodeToString(enc, Base64.NO_WRAP)
        }

        @JavascriptInterface
        fun nativePrankInverse(base64Payload: String): String {
            if (!NativeKernel.isLoaded) throw IllegalStateException("Native C99 kernel unavailable")
            val payload = Base64.decode(base64Payload, Base64.DEFAULT)
            val raw = NativeKernel.prankInverse(payload)
                ?: throw IllegalStateException("Native prankInverse failed")
            return Base64.encodeToString(raw, Base64.NO_WRAP)
        }

        @JavascriptInterface
        fun nativeZlibCompress(base64Input: String): String {
            val raw = Base64.decode(base64Input, Base64.DEFAULT)
            val deflater = Deflater(Deflater.BEST_COMPRESSION)
            deflater.setInput(raw)
            deflater.finish()
            val out = ByteArrayOutputStream(raw.size / 2 + 64)
            val buf = ByteArray(8192)
            while (!deflater.finished()) {
                val n = deflater.deflate(buf)
                out.write(buf, 0, n)
            }
            deflater.end()
            return Base64.encodeToString(out.toByteArray(), Base64.NO_WRAP)
        }

        @JavascriptInterface
        fun nativeZlibDecompress(base64Payload: String): String {
            val payload = Base64.decode(base64Payload, Base64.DEFAULT)
            val inflater = Inflater()
            inflater.setInput(payload)
            val out = ByteArrayOutputStream(payload.size * 2 + 64)
            val buf = ByteArray(8192)
            val maxOut = 128 * 1024 * 1024
            try {
                while (!inflater.finished()) {
                    val n = inflater.inflate(buf)
                    if (n == 0) {
                        if (inflater.needsInput() || inflater.needsDictionary()) {
                            throw IllegalStateException("Incomplete or corrupted zlib stream")
                        }
                        break
                    }
                    if (out.size() + n > maxOut) {
                        throw IllegalStateException("Zlib output exceeds 128 MB safety cap")
                    }
                    out.write(buf, 0, n)
                }
            } finally {
                inflater.end()
            }
            return Base64.encodeToString(out.toByteArray(), Base64.NO_WRAP)
        }

        @JavascriptInterface
        fun saveFileBase64(rawName: String, base64Data: String): String {
            val safeName = File(rawName).name
                .replace(Regex("[^A-Za-z0-9._-]"), "_")
                .ifEmpty { "blackhole_output.bin" }
            val bytes = Base64.decode(base64Data, Base64.DEFAULT)

            return try {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    val values = ContentValues().apply {
                        put(MediaStore.Downloads.DISPLAY_NAME, safeName)
                        put(MediaStore.Downloads.MIME_TYPE, "application/octet-stream")
                        put(MediaStore.Downloads.RELATIVE_PATH, "${Environment.DIRECTORY_DOWNLOADS}/BlackHole")
                    }
                    val uri = contentResolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values)
                        ?: throw IllegalStateException("Failed to create MediaStore entry")
                    contentResolver.openOutputStream(uri)?.use { it.write(bytes) }
                        ?: throw IllegalStateException("Failed to open output stream")
                } else {
                    @Suppress("DEPRECATION")
                    val dir = File(
                        Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS),
                        "BlackHole"
                    )
                    dir.mkdirs()
                    File(dir, safeName).writeBytes(bytes)
                }
                runOnUiThread {
                    Toast.makeText(
                        this@MainActivity,
                        "Сохранено в Downloads/BlackHole/$safeName",
                        Toast.LENGTH_LONG
                    ).show()
                }
                "Downloads/BlackHole/$safeName"
            } catch (e: Exception) {
                runOnUiThread {
                    Toast.makeText(this@MainActivity, "Ошибка сохранения: ${e.message}", Toast.LENGTH_LONG).show()
                }
                throw e
            }
        }
    }
}
