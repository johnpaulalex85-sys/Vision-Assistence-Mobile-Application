package com.visionassistant.app

import android.Manifest
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.view.KeyEvent
import android.view.View
import android.widget.Button
import android.widget.LinearLayout
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat

class MainActivity : AppCompatActivity() {

    private lateinit var previewView: PreviewView
    private lateinit var overlay: OverlayView
    private lateinit var introOverlay: IntroOverlayView
    private lateinit var gestureSurface: GestureSurfaceView
    private lateinit var status: TextView
    private lateinit var helperPanel: LinearLayout
    private lateinit var btnToggleHelpers: Button
    private lateinit var btnAlerts: Button
    private lateinit var btnPractice: Button

    private var service: VisionService? = null
    private var bound = false

    private val main = Handler(Looper.getMainLooper())
    private var lastVolUpMs = 0L
    private var lastVolDownMs = 0L
    private var pendingVolUp: Runnable? = null
    private var pendingVolDown: Runnable? = null

    private val permissions = registerForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) {
        if (has(Manifest.permission.CAMERA)) {
            startAndBindVisionService()
        } else {
            status.text = "Camera permission is required."
        }
    }

    private fun has(p: String) = ContextCompat.checkSelfPermission(this, p) == PackageManager.PERMISSION_GRANTED

    private val connection = object : ServiceConnection {
        override fun onServiceConnected(name: ComponentName?, binder: IBinder?) {
            val s = (binder as? VisionService.LocalBinder)?.service() ?: return
            service = s
            bound = true
            s.onUiUpdate = { state -> renderUi(state) }
            s.attachPreview(previewView)
            if (has(Manifest.permission.CAMERA)) s.ensureCameraStarted()
        }

        override fun onServiceDisconnected(name: ComponentName?) {
            service = null
            bound = false
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        previewView = findViewById(R.id.previewView)
        previewView.scaleType = PreviewView.ScaleType.FILL_CENTER
        overlay = findViewById(R.id.overlay)
        introOverlay = findViewById(R.id.introOverlay)
        gestureSurface = findViewById(R.id.gestureSurface)
        status = findViewById(R.id.status)
        helperPanel = findViewById(R.id.helperPanel)
        btnToggleHelpers = findViewById(R.id.btnToggleHelpers)
        btnAlerts = findViewById(R.id.btnAlerts)
        btnPractice = findViewById(R.id.btnPractice)

        gestureSurface.onTouchStart = { service?.stopIntroIfPlaying() }
        gestureSurface.onAction = { action -> service?.performAction(action) }

        btnToggleHelpers.setOnClickListener {
            service?.stopIntroIfPlaying()
            val show = helperPanel.visibility != View.VISIBLE
            helperPanel.visibility = if (show) View.VISIBLE else View.GONE
            btnToggleHelpers.text = if (show) "Hide" else "Buttons"
        }

        findViewById<Button>(R.id.btnListen).setOnClickListener { service?.performAction(GestureAction.LISTEN) }
        findViewById<Button>(R.id.btnRead).setOnClickListener { service?.performAction(GestureAction.READ_TEXT) }
        findViewById<Button>(R.id.btnDescribe).setOnClickListener { service?.performAction(GestureAction.DESCRIBE) }
        findViewById<Button>(R.id.btnWho).setOnClickListener { service?.performAction(GestureAction.WHO_IS_THIS) }
        findViewById<Button>(R.id.btnRemember).setOnClickListener { service?.performAction(GestureAction.REMEMBER_FACE) }
        btnAlerts.setOnClickListener { service?.performAction(GestureAction.TOGGLE_ALERTS) }
        btnPractice.setOnClickListener { service?.performAction(GestureAction.TOGGLE_PRACTICE) }
        findViewById<Button>(R.id.btnHelp).setOnClickListener { service?.performAction(GestureAction.HELP) }
        findViewById<Button>(R.id.btnBarcode).setOnClickListener { service?.performAction(GestureAction.SCAN_BARCODE) }
        findViewById<Button>(R.id.btnColour).setOnClickListener { service?.performAction(GestureAction.IDENTIFY_COLOUR) }
        findViewById<Button>(R.id.btnLabel).setOnClickListener { service?.performAction(GestureAction.READ_LABEL) }
        findViewById<Button>(R.id.btnCurrency).setOnClickListener { service?.performAction(GestureAction.IDENTIFY_CURRENCY) }

        val needed = buildList {
            if (!has(Manifest.permission.CAMERA)) add(Manifest.permission.CAMERA)
            if (!has(Manifest.permission.RECORD_AUDIO)) add(Manifest.permission.RECORD_AUDIO)
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU && !has(Manifest.permission.POST_NOTIFICATIONS)) {
                add(Manifest.permission.POST_NOTIFICATIONS)
            }
        }
        if (needed.isEmpty()) {
            startAndBindVisionService()
        } else {
            permissions.launch(needed.toTypedArray())
        }
    }

    private fun startAndBindVisionService() {
        val intent = Intent(this, VisionService::class.java)
        ContextCompat.startForegroundService(this, intent)
        bindService(intent, connection, Context.BIND_AUTO_CREATE)
    }

    override fun onStart() {
        super.onStart()
        if (has(Manifest.permission.CAMERA) && !bound) {
            bindService(Intent(this, VisionService::class.java), connection, Context.BIND_AUTO_CREATE)
        } else {
            service?.attachPreview(previewView)
        }
    }

    override fun onStop() {
        service?.detachPreview()
        super.onStop()
    }

    override fun onDestroy() {
        pendingVolUp?.let { main.removeCallbacks(it) }
        pendingVolDown?.let { main.removeCallbacks(it) }
        service?.onUiUpdate = null
        if (bound) {
            unbindService(connection)
            bound = false
        }
        super.onDestroy()
    }

    private fun renderUi(state: UiState) {
        overlay.update(state.detections, state.frameWidth, state.frameHeight, state.wallDanger)
        introOverlay.showStep(state.introStep)
        status.text = state.statusText
        btnAlerts.text = if (state.alertsOn) "Alerts: ON" else "Alerts: PAUSED"
        btnPractice.text = if (state.practiceMode) "Exit Prac" else "Practice"
    }

    /**
     * Hardware keys for eyes-free use:
     * - Volume Down: single press = voice command, double press = pause/resume alerts
     * - Volume Up: single press = describe scene, double press = read text
     */
    override fun onKeyDown(keyCode: Int, event: KeyEvent?): Boolean {
        if (event?.repeatCount != 0) {
            if (keyCode == KeyEvent.KEYCODE_VOLUME_DOWN || keyCode == KeyEvent.KEYCODE_VOLUME_UP) return true
            return super.onKeyDown(keyCode, event)
        }
        val now = System.currentTimeMillis()
        when (keyCode) {
            KeyEvent.KEYCODE_VOLUME_DOWN -> {
                service?.stopIntroIfPlaying()
                if (now - lastVolDownMs < DOUBLE_KEY_MS) {
                    pendingVolDown?.let { main.removeCallbacks(it) }
                    pendingVolDown = null
                    lastVolDownMs = 0L
                    service?.performAction(GestureAction.TOGGLE_ALERTS)
                } else {
                    lastVolDownMs = now
                    val r = Runnable {
                        pendingVolDown = null
                        service?.performAction(GestureAction.LISTEN)
                    }
                    pendingVolDown = r
                    main.postDelayed(r, DOUBLE_KEY_MS)
                }
                return true
            }
            KeyEvent.KEYCODE_VOLUME_UP -> {
                service?.stopIntroIfPlaying()
                if (now - lastVolUpMs < DOUBLE_KEY_MS) {
                    pendingVolUp?.let { main.removeCallbacks(it) }
                    pendingVolUp = null
                    lastVolUpMs = 0L
                    service?.performAction(GestureAction.READ_TEXT)
                } else {
                    lastVolUpMs = now
                    val r = Runnable {
                        pendingVolUp = null
                        service?.performAction(GestureAction.DESCRIBE)
                    }
                    pendingVolUp = r
                    main.postDelayed(r, DOUBLE_KEY_MS)
                }
                return true
            }
        }
        return super.onKeyDown(keyCode, event)
    }

    companion object {
        private const val DOUBLE_KEY_MS = 320L
    }
}
