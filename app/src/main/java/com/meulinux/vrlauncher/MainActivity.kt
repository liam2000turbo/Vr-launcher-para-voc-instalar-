package com.meulinux.vrlauncher

import android.Manifest
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.RectF
import android.os.Bundle
import android.os.SystemClock
import android.text.TextUtils
import android.util.Size
import android.view.View
import android.view.WindowManager
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import androidx.core.graphics.drawable.toBitmap
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import androidx.lifecycle.LifecycleOwner
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarker
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarkerResult
import java.util.concurrent.Executors
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max

// ============================ MainActivity ============================

class MainActivity : ComponentActivity() {

    private lateinit var view: StereoView
    private var tracker: HandTracker? = null

    private val askCamera =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { ok ->
            if (ok) startTracking()
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        view = StereoView(this)
        setContentView(view)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        hideSystemUi()

        view.onLaunch = { app ->
            packageManager.getLaunchIntentForPackage(app.pkg)?.let { startActivity(it) }
        }
        loadApps()

        if (checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            startTracking()
        } else {
            askCamera.launch(Manifest.permission.CAMERA)
        }
    }

    private fun startTracking() {
        if (tracker != null) return
        tracker = HandTracker(this) { view.onHand(it) }.also { it.start(this) }
    }

    private fun loadApps() = Executors.newSingleThreadExecutor().execute {
        val pm = packageManager
        val intent = Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_LAUNCHER)
        val list = pm.queryIntentActivities(intent, 0)
            .filter { it.activityInfo.packageName != packageName }
            .map {
                StereoView.AppItem(
                    label = it.loadLabel(pm).toString(),
                    pkg = it.activityInfo.packageName,
                    icon = it.loadIcon(pm).toBitmap(192, 192)
                )
            }
            .sortedBy { it.label.lowercase() }
        view.setApps(list)
    }

    private fun hideSystemUi() {
        WindowCompat.setDecorFitsSystemWindows(window, false)
        WindowInsetsControllerCompat(window, view).apply {
            hide(WindowInsetsCompat.Type.systemBars())
            systemBarsBehavior = WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
        }
    }

    override fun onDestroy() {
        tracker?.stop()
        super.onDestroy()
    }
}

// ============================ HandTracker ============================

/** 21 pontos da mão (x,y normalizados 0..1) e se o gesto de pinça está ativo. */
data class HandState(val points: List<Pair<Float, Float>>, val pinching: Boolean)

class HandTracker(
    private val context: Context,
    private val onHand: (HandState?) -> Unit
) {
    private val executor = Executors.newSingleThreadExecutor()
    private var landmarker: HandLandmarker? = null
    private var pinching = false

    fun start(owner: LifecycleOwner) {
        val options = HandLandmarker.HandLandmarkerOptions.builder()
            .setBaseOptions(BaseOptions.builder().setModelAssetPath("hand_landmarker.task").build())
            .setRunningMode(RunningMode.LIVE_STREAM)
            .setNumHands(1)
            .setResultListener { result, _ -> handle(result) }
            .build()
        landmarker = HandLandmarker.createFromOptions(context, options)

        val future = ProcessCameraProvider.getInstance(context)
        future.addListener({
            val analysis = ImageAnalysis.Builder()
                .setTargetResolution(Size(640, 480))
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()
            analysis.setAnalyzer(executor, ::analyze)
            val provider = future.get()
            provider.unbindAll()
            // Câmera TRASEIRA: no óculos de papelão ela aponta para a frente.
            provider.bindToLifecycle(owner, CameraSelector.DEFAULT_BACK_CAMERA, analysis)
        }, ContextCompat.getMainExecutor(context))
    }

    private fun analyze(proxy: ImageProxy) {
        val rotation = proxy.imageInfo.rotationDegrees.toFloat()
        val bmp: Bitmap = proxy.toBitmap()
        proxy.close()
        val m = Matrix().apply { postRotate(rotation) }
        val upright = Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, m, true)
        landmarker?.detectAsync(BitmapImageBuilder(upright).build(), SystemClock.uptimeMillis())
    }

    private fun handle(result: HandLandmarkerResult) {
        val lm = result.landmarks().firstOrNull()
        if (lm == null) {
            pinching = false
            onHand(null)
            return
        }
        val pts = lm.map { it.x() to it.y() }
        // Pinça = distância polegar(4)–indicador(8) relativa ao tamanho da mão (pulso 0 → dedo médio 9).
        val handSize = dist(pts[0], pts[9]).coerceAtLeast(0.01f)
        val ratio = dist(pts[4], pts[8]) / handSize
        pinching = if (pinching) ratio < 0.45f else ratio < 0.30f // histerese
        onHand(HandState(pts, pinching))
    }

    private fun dist(a: Pair<Float, Float>, b: Pair<Float, Float>) =
        hypot(a.first - b.first, a.second - b.second)

    fun stop() {
        landmarker?.close()
        executor.shutdown()
    }
}

// ============================ StereoView ============================

/**
 * Desenha o launcher DUAS vezes (olho esquerdo | olho direito), lado a lado,
 * e processa o cursor da mão: pinça sobre ícone = abrir; pinça + arrastar = rolar.
 */
class StereoView(context: Context) : View(context) {

    data class AppItem(val label: String, val pkg: String, val icon: Bitmap)

    var onLaunch: ((AppItem) -> Unit)? = null

    private var apps: List<AppItem> = emptyList()
    private var hand: HandState? = null

    private var cx = 0.5f
    private var cy = 0.5f
    private var scroll = 0f
    private var wasPinching = false
    private var downX = 0f
    private var downScroll = 0f
    private var moved = false
    private var downItem: AppItem? = null

    private val rows = 2
    /** Deslocamento (px) entre os olhos: aumente para mudar a "profundidade". */
    private val ipdShift = 10f

    private val bgPaint = Paint().apply { color = Color.rgb(12, 14, 28) }
    private val cardPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.argb(60, 255, 255, 255) }
    private val hoverPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.argb(140, 90, 170, 255) }
    private val iconPaint = Paint(Paint.FILTER_BITMAP_FLAG or Paint.ANTI_ALIAS_FLAG)
    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE; textAlign = Paint.Align.CENTER
    }
    private val dotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.argb(150, 255, 255, 255) }
    private val cursorPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE; strokeWidth = 6f
    }

    private val eyeW get() = width / 2f
    private val icon get() = height * 0.26f
    private val gap get() = height * 0.07f
    private val labelH get() = height * 0.08f
    private val pad get() = eyeW * 0.10f
    private val top get() = (height - rows * (icon + labelH + gap) + gap) / 2f

    private fun rectOf(i: Int): RectF {
        val col = i / rows
        val row = i % rows
        val x = pad + col * (icon + gap) - scroll
        val y = top + row * (icon + labelH + gap)
        return RectF(x, y, x + icon, y + icon)
    }

    private fun maxScroll(): Float {
        val cols = (apps.size + rows - 1) / rows
        return max(0f, pad * 2 + cols * (icon + gap) - gap - eyeW)
    }

    private fun itemAt(x: Float, y: Float): AppItem? =
        apps.indices.firstOrNull { rectOf(it).contains(x, y) }?.let { apps[it] }

    fun setApps(list: List<AppItem>) = post { apps = list; invalidate() }

    /** Chamado pela thread da câmera; processa na thread de UI. */
    fun onHand(h: HandState?) = post {
        hand = h
        if (h != null) {
            val tx = (h.points[4].first + h.points[8].first) / 2f
            val ty = (h.points[4].second + h.points[8].second) / 2f
            cx += (tx - cx) * 0.4f
            cy += (ty - cy) * 0.4f
            val ex = cx * eyeW
            val ey = cy * height

            if (h.pinching && !wasPinching) {
                downX = ex; downScroll = scroll; moved = false; downItem = itemAt(ex, ey)
            }
            if (h.pinching) {
                val dx = ex - downX
                if (abs(dx) > height * 0.05f) moved = true
                if (moved) scroll = (downScroll - dx).coerceIn(0f, maxScroll())
            }
            if (!h.pinching && wasPinching && !moved) downItem?.let { onLaunch?.invoke(it) }
            wasPinching = h.pinching
        } else {
            wasPinching = false
        }
        invalidate()
    }

    override fun onDraw(c: Canvas) {
        val w = eyeW
        for (eye in 0..1) {
            c.save()
            c.clipRect(eye * w, 0f, (eye + 1) * w, height.toFloat())
            c.drawRect(eye * w, 0f, (eye + 1) * w, height.toFloat(), bgPaint)
            c.translate(eye * w + if (eye == 0) ipdShift else -ipdShift, 0f)
            drawScene(c)
            c.restore()
        }
    }

    private fun drawScene(c: Canvas) {
        val h = hand
        val ex = cx * eyeW
        val ey = cy * height
        val hovered = if (h != null) itemAt(ex, ey) else null

        textPaint.textSize = labelH * 0.55f
        for (i in apps.indices) {
            val r = rectOf(i)
            if (r.right < 0 || r.left > eyeW) continue
            val app = apps[i]
            val card = RectF(r).apply { inset(-gap * 0.25f, -gap * 0.25f) }
            c.drawRoundRect(card, 28f, 28f, if (app === hovered) hoverPaint else cardPaint)
            c.drawBitmap(app.icon, null, r, iconPaint)
            val label = TextUtils.ellipsize(app.label, textPaint, icon * 1.4f, TextUtils.TruncateAt.END).toString()
            c.drawText(label, r.centerX(), r.bottom + labelH * 0.85f, textPaint)
        }

        if (h == null) {
            textPaint.textSize = labelH * 0.5f
            c.drawText("Mostre a mão para a câmera (pinça = clicar)", eyeW / 2f, height - labelH * 0.6f, textPaint)
            return
        }
        for ((px, py) in h.points) c.drawCircle(px * eyeW, py * height, 5f, dotPaint)
        cursorPaint.color = if (h.pinching) Color.rgb(80, 255, 120) else Color.WHITE
        c.drawCircle(ex, ey, icon * (if (h.pinching) 0.06f else 0.09f), cursorPaint)
    }
}
